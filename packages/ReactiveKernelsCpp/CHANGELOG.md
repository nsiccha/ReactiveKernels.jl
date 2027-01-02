# Changelog

## 0.1.47

- `cpp_source` leaves out a broadcast of `exp` or `logistic` that nothing reads, whatever its
  operand is. Before, it asked first how the operand was computed. A conversion to
  `Vector{Float32}` or another use still keeps it. Needs ReactiveKernels 0.2.562.

## 0.1.46

- When a stable rewrite leaves a broadcast of `exp` or `logistic` unread,
  `cpp_source` checks how the operand was computed before omitting the broadcast.
  For example, with `x::Vector{Float64}`, `a = x .* 1.0` and
  `b::Vector{Float64} = exp.(a)`, a later `log.(b)` can use `a` directly.
  If the caller supplies `a`, the multiplication no longer establishes its type.
  A conversion to `Vector{Float32}` or another use of `b` keeps the exponential.

## 0.1.45

- **Fixed:** `cpp_source` refused a kernel built from an expression, `KernelSpec(expr)`, that calls a
  kernel `f` with a derivative rule in a function, such as `map(x -> f(x), xs)` or
  `sum(x -> f(x), xs)`. The message was "a derivative region's argument count differs from its
  source plan". Such a function is now read from the source of its step, as a comprehension is since
  0.1.9. Needs ReactiveKernels 0.2.553.
- **Fixed:** `cpp_source` refused the kernel of a `Procedure` that calls a `@kernel` with a comprehension
  or a function in an arm or the condition of a branch, such as `a > 0 ? [a * x for x in w] : w`.
  The message was "an embedded operation whose source Julia owns … has no generated body, and no
  recipe source reached it". The called kernel alone had its C++.

## 0.1.44

- On single-threaded wasm32 WASI builds without atomics, the C shim from
  `cpp_wasm_bindings` reserves up to a quarter of the current memory in extra
  pages. This reduces repeated copying in browsers that move memory when it
  grows. If the reservation fails, it halves the extra space on each retry
  until the request fits or even the required pages are unavailable.
  Regenerate the shim and relink the module to use this change.

## 0.1.43

- **Fixed, wrong value without an error:** with `runtime = :portable`, a list that holds `view(v, idx)` no
  longer gives the old entries after a write to `v` or `idx`. With `rows = [view(w, idx), view(w, idx)]`,
  `w[1] = 9.0` and `rows[1][1]`, Julia reads 9.0 and the C++ read the entry from before the write. Such a
  read now stops the export with a `CppEmissionError`, as it already did for a tuple. This covers vector
  literals, comprehensions, `map`, dotted calls, `fill`, lists in lists and tuples, gathers, joins and
  copies of a list, and lists that a helper returns. Read the list before the write, build it again after
  the write, or hold `copy(view(v, idx))` to keep the old entries.
- A list is checked as a whole: after a write to `v`, reading an element that does not view `v` is refused
  too if another element does. `length(list)`, `size(list)` and `eachindex(list)` still translate.
- **Fixed, wrong value without an error:** `q = view(rows[1], idx)` with `rows = [w, w]` is taken again
  where it is read after a write to `w`.

## 0.1.42

- Exported C++ rounds a product before it is added or subtracted, as Julia does, also when it is
  compiled for a processor with fused multiply-add instructions (`-march=native`, arm64). Before,
  `sqrt(a*a - b*b)` with `a == b` gave `NaN`, `1e-8` or an error status there with GCC, and a complex
  product such as `z * conj(z)` had an imaginary part other than 0 with clang. The printed file now
  turns the compiler's merging off for its own code, and gives the setting back before every header
  it includes and at its end. Export again to get this, or compile an older file with
  `-ffp-contract=off`. `muladd` and `evalpoly` still use one fused operation where the processor has
  it. The functions of `cpp_function` have the same lines.
- GCC no longer inlines a printed function into C++ of your own in the same file, because the two
  have different settings. A call costs about 1 ns there, which only a loop over a very small
  function shows.

## 0.1.41

- With `runtime = :portable`, `cpp_source` translates a gather `v[idx]`, `v[mask]` or
  `view(v, idx)` of a vector whose elements are vectors, matrices, tuples or named tuples of
  numbers or of each other, at any depth, such as a `Vector{Vector{Vector{Float64}}}`. Before, it
  took only numbers, vectors of numbers, and tuples of numbers as elements. `reduce(vcat, rows)`
  joins vectors of such elements too. The result holds the same inner arrays, as in Julia, so a
  write into one of them stops the export with a `CppEmissionError`.

## 0.1.40

- The R and JavaScript functions from `cpp_r_bindings` and `cpp_wasm_bindings` evaluate the C++ entry
  once per call. They evaluated it twice at the first call and three times whenever a result was
  larger than the one before. Write the C++ and the bindings again and compile both to get this.
  New JavaScript also works with a module that is already compiled: it then allocates the largest
  sizes so far, so only the first call and results larger than all earlier ones cost more than one
  evaluation.
- A portable C++ entry `name` with a vector, matrix or nested result has two more functions for a caller
  that does not know the sizes: `name_hold` evaluates the entry, writes the sizes and keeps the
  result in the workspace, and `name_take` copies it into buffers of these sizes. The existing functions
  behave as before. Bindings refuse two entries whose generated names collide, such as `f` and
  `f_hold`.

## 0.1.39

- `cpp_source` translates a read, after a `while true` loop, of a local that only the loop's body
  assigns, as Julia allows where `local part` stands before the loop. Such a loop runs at least one
  round, so the local has a value when every path to a `break` assigns it. Before, the export stopped
  with "read before assignment". It still stops where a `break` can come before the assignment. The
  `KernelSpec` of a procedure with `peeled_repeat(...; captured, positive = :any)` prints this form.

## 0.1.38

- **Fixed, wrong value without an error:** `cpp_source` computes the operands of a chain such as `a < b < c`
  in the order of the Julia that runs. It matters where an operand gives a name another value. From Julia 1.14
  on, `a` comes before `b`: with `k = 1`, `(k = 2k; k) < (k += 3; k) < 9` compares 2 with 5. Before 1.14, `b` comes
  first, and a `b` that is a name is read again for the second comparison: in `0 < k < (k = 50; 3) < 9`, 50 is
  compared with 3. The C++ had read such a name once.

## 0.1.37

- `cpp_source`, `cpp_entry` and `cpp_header` refuse the names that only the headers of macOS or
  Windows use, such as `time`, `signal`, `wait` and `itoa`. C++ exported under such a name on Linux
  did not compile on the other system. They are refused on every system, because a source is often
  compiled on another one than it was exported on. A kernel exported as `time` or `signal` needs
  another name from this version on, such as `time_kernel`.
- `cpp_function` refuses the types, variables and macros among them, such as `timezone`, `DOMAIN`
  and `HUGE`. It still takes `time`, because a C++ function may share the name of a C function.

## 0.1.36

- **Fixed:** `===` and `!==` of a `Symbol` that the C++ code holds and a literal one, as in
  `t.mode === :plain` of a named tuple `t`, give Julia's answer. The C++ from `cpp_source` took
  them as never the same, without an error. This concerned a `Symbol` from a named tuple, a tuple
  or a vector, and one chosen by a condition. `==` of two `Symbol`s was right. Two such
  `Symbol`s can now be compared by `===` too. Print the C++ again with `cpp_source` to get the
  repair.
- **Fixed:** `==` of a `Symbol` and a string with the same text, as in `t.mode == "plain"`, is
  false, as in Julia. It was true, without an error.
- `===` of a computed tuple and a constant one, and of a field that holds `π` and `π`, stops the
  export with a `CppEmissionError`. Both were false without an error, where Julia can give true.

## 0.1.35

- On Julia 1.14, `cpp_source` follows the stricter rule that Julia has there for `A[...] = B`: a `B` with
  two or more axes must have the extents of the slice in the same order, apart from last axes of
  extent 1. Julia 1.14 raises a `DimensionMismatch` for a 1 × 6 matrix stored into a 2 × 3 slice, and
  the C++ returns status 1 or throws. Before, it filled the slice. On earlier versions nothing changes.

## 0.1.34

- `cpp_data_split` stores each distinct row once when row-wise steps follow a
  data table, such as `table .- a` or `mask .* table`, as `data_split` of
  ReactiveKernels 0.2.522 does. The prepared fields of such a matrix `basis`
  are `basis_compact` and `basis_index` in place of `basis`, so the C records
  change: regenerate both entries and their bindings together, or pass
  `compact_rows = false`.

## 0.1.33

- The C++ from `cpp_source` runs the input checks (`input_check!`) of a kernel that another
  one calls, also in a plate or scan. Like any other, such a check needs a C++ translation,
  and the export stops without one. Requires ReactiveKernels 0.2.505.

## 0.1.32

- **Fixed:** on Windows, the C++ from `cpp_source` for `logabsgamma` and `logabsbeta` of `Float32`
  operands gives the right value for a negative number close to zero. Compiled with MinGW it gave
  infinity, without an error, for a negative number closer to zero than about 2.6e-23, because
  MinGW's `lgammaf` does. Print the C++ again with `cpp_source` to get the repair. `Float64`
  operands, Linux and macOS were not affected.

## 0.1.31

- On Windows, `cpp_source` of a kernel with a Fourier transform or `erfcx` works from a git
  checkout too. Git wrote the C++ files that the exporter reads with Windows line ends, and it
  stopped with "the vendored pocketfft header lost its leading license comment". An existing
  checkout needs these files written again: delete `packages/ReactiveKernelsCpp/src/pocketfft`
  and `packages/ReactiveKernelsCpp/src/faddeeva`, then run `git checkout -- packages/ReactiveKernelsCpp/src`.
  An installed package was not affected.
- On Windows, `cpp_library` leaves out `-fPIC`, which clang refuses for the MSVC target. That
  clang exports a function only if told its name, as in `link_flags = ["-Wl,/EXPORT:energy"]`.

## 0.1.30

- **Fixed:** a NaN constant with another sign or payload than `NaN` keeps its bits in the C++ from
  `cpp_source`. Such a value can be spliced into a kernel with `@eval` and `$`. It was
  written as the usual NaN, so `x === $value` gave `false` in C++ where Julia gives `true`, without
  an error. `ProceduresCpp.cpp_function` does the same; its text needs the current `cpp_prelude()`.

## 0.1.29

- With the default runtime, the C++ from `cpp_source` for `vec(A)` of a matrix or
  three-dimensional array computed in the kernel, and for `permutedims(v)` of a vector,
  works when clang compiles it, so also on macOS. It threw `std::invalid_argument`
  ("RK reshape dimensions") for every array that is not empty: one call moved the array
  and read its length, and clang moves first. GCC was not affected. Print the C++ again
  with `cpp_source` to get the repair.

## 0.1.28

- Portable C++ export now handles a call to a helper that always throws, such
  as the size check in a generated gradient. The printer tried to inspect the
  fields of a result the helper never returns.

## 0.1.27

- `cpp_source` keeps a check that returns `nothing` without declaring a C++ variable
  for its result. An empty initializer prevented compilation, for example when
  exporting the slope by `q` of `sum(exp, y .* q[1])`.
- With `runtime = :exceptions`, a check such as `x >= -2 || throw(ArgumentError("x is below -2"))`
  could stop translation when the printer looked for array fields in the result of
  `throw`. A throwing branch returns no value.

## 0.1.26

- **Fixed:** in a call with a keyword, `cpp_source` computed some arguments in another order than Julia. Where
  one argument assigns a name that another reads, as in `f(p.a; by = (p = (; a = x); 1.0))`, the module
  gave wrong numbers without an error. This affected a field, a splat and a keyword before the `;`.
  A splat was affected also without a keyword, as in `f((v,)..., (v = [x, 3.0]; 1.0))`.
  So was a generator whose `init` assigns what it runs over: `sum((2a for a in v); init = (v = [x]; 1.0))`.
  The generator's input and `init` now follow Julia's argument order even when they use
  different names for the same array or the call puts `init` first.
  Needs ReactiveKernels 0.2.460.
- `cpp_source` takes an input declared `AbstractVector{Float64}` as `Vector{Float64}`, and
  `AbstractMatrix{Float64}` as `Matrix{Float64}`, where `types` does not name it. It stopped before.
  A kernel can so take views in Julia, and its export needs no `types`. Where the element type
  or the number of dimensions is open, as in `Real` or `AbstractVector`, it still stops.
  `cpp_entry` and `cpp_data_split` do the same, and the split lists the type it took in `types`.

## 0.1.25

- `cpp_source` takes a dotted chain of comparisons, as in `sum(w .* (0.0 .< w .< b))`,
  also with plain comparisons in it (`0.0 < b .< w`). It stopped with "unresolved name
  `.<`". Needs ReactiveKernels 0.2.451.

## 0.1.24

- With `runtime = :portable`, `cpp_source` of `exp`, `log`, `sqrt`, `sin`, `cos`, `tan`,
  `tanh` or `atanh` of a whole matrix says that the call is not translated, and to write
  `exp.(x)` if each entry is meant. It ended in "no method matching
  AbstractFloat(::Type{Matrix{Float64}})". The default runtime takes no matrix as an input.

## 0.1.23

- `cpp_source` exports a plate cell that finds the entries it reads of another
  plate's array with a function of the module, as `values[coord(a, r, j)]`. It
  refused with "no translation for the rows of". The code computes the whole
  array, as it does where `coord` is passed in `bindings`, so an entry that throws,
  such as the `log` of a negative number, does so also where the cell does not read
  it. The native cell computes only the entries it reads. Requires
  ReactiveKernels 0.2.445.

## 0.1.22

- `cpp_source` translates `sum` and `prod` with `init` over an array,
  `sum(abs, v; init = 0.0)`, and `prod`, `maximum` and `minimum` over a
  generator, `maximum(abs(x) for x in v; init = 0.0)`, with or without `init`.
  `maximum` and `minimum` with `init` also take a tuple or a number. No
  entries give `init`. Earlier versions stopped with `CppEmissionError`.
- **Fixed:** emit C++ again that calls `sum` with a function beside a generator,
  `sum(abs, (x for x in v))`. The function was left out without an error, so the
  sum of -1 and 2 was 1 instead of 3.

## 0.1.21

- `cpp_source`, `cpp_entry` and `cpp_header` refuse a `name` that C++ or the C library
  already has, such as `double`, `size_t`, `round`, `gamma` or `index`. They returned a
  source that the C++ compiler then refused. Names that only the headers of Eigen,
  Boost, CBLAS or the FFT bring in, such as `time` or `link`, are refused only for a
  source that includes them. `ProceduresCpp.cpp_function` refuses the types and macros
  of the headers too. It still takes `round`, which is an overload there.

## 0.1.20

- **Fixed, wrong value, without an error:** `cpp_source` of a `plate_cell` or
  `plate_partition` that reads one row of a dotted call over array cells, such
  as `loc = norm2.(cells)`, applied the call to each number of that row's cell
  instead of to the cell. A cell that adds up `loc[i]` then got another number,
  and one that uses it as a number raised `CppEmissionError`. Generate such
  sources again. Needs ReactiveKernels 0.2.434.

## 0.1.19

- `cpp_source` takes a loop with the mark that `@simd` leaves,
  `Expr(:loopinfo, Symbol("julia.simdloop"), nothing)`, as generated source writes it, such
  as a gradient of ReactiveKernelsDerivatives. It prints the loop as it does one under
  `@simd` itself. It was refused as "source construct `loopinfo`".

## 0.1.18

- `cpp_source` translates a dotted call with keywords, `f.(x; k = v)`. As in
  Julia, only `x` broadcasts, and `v` is computed once and goes whole to every
  call, also when it is an array. Earlier versions stopped with
  "a compile-time value `f` reached a numerical operand". A splat beside a
  keyword in a dotted call raises `CppEmissionError`.
  Needs ReactiveKernels 0.2.426.

## 0.1.17

- `cpp_data_split` prepares eligible data matrices on distinct rows
  before shared or grouped products. Regenerate both entries and bindings
  together when adopting the new layout.
  **Breaking:** Prepared fields for these products change. Use
  `compact_rows = false` on the split to retain the previous layout, or
  name the full matrix in `keep` or `want` to retain that matrix.

- On WebAssembly, Eigen uses heap storage for dynamically sized work
  buffers by default. Dense products could exceed the default stack.

## 0.1.16

- Regenerate R bindings to reject factors on ordinary numeric and Boolean
  inputs. Earlier bindings silently read the integer codes. Pass
  `as.integer(f)` to use codes explicitly. Categorical inputs still read labels.

## 0.1.15

- **Fixed:** Portable C++ can return an array's block to the workspace
  after its last reader, even when several steps read it in one plate
  cell. A chain of vector updates can now reuse blocks within the cell.
  Regenerate the C++ source to get this change.

## 0.1.14

- **Added:** `cpp_source` translates generators and comprehensions in a function
  built with `compile_helper`, such as `sum(2v for v in x)` and `[v * s for v in x]`,
  also typed, filtered, nested or over several ranges. It refused them all. Requires
  ReactiveKernels 0.2.402.

## 0.1.13

- **Fixed:** in nested loops, a body that assigns an outer loop's variable begins with what an
  inner loop's range assigned to it, as in
  `for v in x, u in (v = v + 1.0; 1:2); v += 1.0; s += v * u; end`. Both runtimes gave a wrong
  value. This needs ReactiveKernels 0.2.400.
- **Added:** `a && break` and `a || break` leave nested loops such as `for i in 1:n, j in 1:m`,
  and `a && (x = y; break)` is a statement in any loop. They were refused with
  "non-Boolean control operand is not translated yet".

## 0.1.12

- **Fixed:** a generator sum, a comprehension or `Tuple(… for q in t)` whose body assigns
  an input to an array's name, as in `sum((b[1] += t; b = x; b[1]) for t in 1:3)`, is
  refused with a `CppEmissionError` where a later step, or the code after it, writes
  entries of `b`. In Julia those writes go into `x`. The exception runtime gave a wrong
  value, and for the `Tuple` form the portable runtime did too. A body that only reads
  `b` translates as before.
- **Fixed:** the body or the filter of a generator sum or comprehension can assign its
  own variable, as in `sum((v = v * 2.0; v) for v in x)` and
  `[(b = b .* 2.0; b[1]) for b in bs]`. The C++ did not compile. As in Julia, the
  sequence and the next step keep their own value.
- **Fixed:** in a comprehension with a filter or nested `for` clauses, each element has the
  clauses' variables of its own. `[(v = v + 1.0; v * u) for v in x for u in 1:2]` changed
  `v` for the elements after it, and in `[(v = v * 2.0; v) for v in x if (v = v + 1.0; v > 2.0)]`
  the element read the filter's `v`. Both runtimes gave a wrong value.
- **Fixed:** a generator in the body of a `for` loop can assign the loop's variable, as in
  `for v in x; s += sum((v = v + 1.0; v * u) for u in 1:2); end`. The C++ did not compile.
  This needs ReactiveKernels 0.2.397.

## 0.1.11

- **Added:** `cpp_source` translates integer ranges with a step, such as
  `for i in length(x):-1:1` and `x[a:s:b]`, and `promote_type` of known types,
  as in `convert(promote_type(Float64, typeof(a)), a)`, in both runtimes.
- **Added:** in the exception runtime, a helper may write its array argument
  and return it. Both names then hold one array, so a later write through
  either is read through both. A tuple may hold arrays.
- **Added:** in the exception runtime, one tuple or named tuple WANT returns
  through input and output records:
  `void name(const name_inputs*, name_outputs*)`. The records are those of
  `runtime = :portable`; errors throw. Scalar and vector entries keep their
  signatures.
- **Fixed:** in the exception runtime, `a = b = zeros(n)` gives both names one
  array. A write through `a` was not read through `b`.

## 0.1.10

- **Fixed:** a generator sum or comprehension whose body assigns an array of the
  function around it, such as `sum((b = b .* 2.0; b[1]) for t in 1:3)`, keeps that
  array for the next step and for the code after the loop. The portable runtime
  freed it at the end of each step and then read it. It now frees the array that a
  step replaces, so storage does not grow with the number of steps.
- **Fixed:** such a body can also assign the name of the sequence it runs over, as in
  `[(b = b .* 2.0; v * u) for v in b, u in 1:3]`. The loops run over the first value
  of `b`, as in Julia. The exception runtime read freed storage there. It now runs
  over a copy, and refuses with a `CppEmissionError` where the body also writes
  entries of that array.
- **Fixed:** the portable runtime refuses `===` in such a body where a later step can
  change which array a name holds, as it does in a `for` loop. It decided the
  comparison once for all steps, which gave a wrong value. The exception runtime
  already refused these programs.

## 0.1.9

- **Fixed:** `cpp_source` translates comprehensions and generators in a kernel
  built from an expression, `KernelSpec(expr; mod)` or `kernel_from_expr`. It
  refused every one with "call to Base.Generator … has no C++ translation". The
  C++ is the same as for the `@kernel` with that definition.

## 0.1.8

- **Fixed:** `cpp_source` keeps an operand's array where a later operand of the
  same expression assigns its name another one. `f(a, (a = ones(n); 1.0))` passed
  the new array to `f`; it passes the first one, as Julia does. This holds for
  calls, dotted calls, tuples, indices, keywords and `.=`. The portable runtime
  keeps the array itself. The exception runtime keeps a copy, and refuses with a
  `CppEmissionError` where a later operand also writes into the array.
- **Fixed:** `a[i] = x` evaluates `x` before `i`, and the keywords of a call run
  in Julia's order. `a[i] = (i = 2; 9.0)` could store at the wrong position. A
  dotted call reads a view at integer positions after a later operand's write
  into its parent.

## 0.1.7

- `cpp_source` translates plates over `eachrow` and `eachcol` of matrices.
  Cells can read the vectors directly or pass them to a `@traceable`
  helper. For example, `plate(eachrow(Y), eachrow(M))` pairs observations
  with rows of a computed matrix. Both dimensions can change between calls.

## 0.1.6

- `cpp_source` translates `===` and `!==` of arrays when it can trace their
  identity, including an alias or a copy of an input. It still refuses to
  compare two separate input arrays whose Julia identity the ABI cannot tell.

## 0.1.5

- `cpp_source` now gives a function that writes into another statement's
  array its own copy. A plate cell gets a fresh copy on every iteration.
  Elsewhere a write to a borrowed input is still refused. This needs
  ReactiveKernels 0.2.366.

## 0.1.4

- **Added:** `cpp_source` and `cpp_entry` translate `vcat` and `hcat` (`[a; b]`, `[a b]`) with
  transposed operands, `vcat(M, transpose(v))`, `vcat(transpose(u), transpose(v))` or
  `hcat(transpose(A), B)`. They raised `CppEmissionError` ("a transposed vector has no C++
  storage of its own"). The operand is read in place. `hcat` of transposed vectors is a
  transposed vector, as in Julia.
- **Fixed:** in `cpp_source`, `z = vcat(M, w .+ 1)` with a matrix `M` of one column, right after
  `w = x .* 2` that only this statement reads, is a matrix, as in Julia. The source did not
  compile, because it declared a vector.

## 0.1.3

- `cpp_source` refuses a helper that calls itself until a value ends it, with an error
  that names the helper. It overflowed the stack, or did not return where an argument's
  type grows at every call. This needs ReactiveKernels 0.2.352.

## 0.1.2

- The C++ generator's files are in this package now: `cpp_source` and its
  siblings work once it is loaded. The declared names are the same. So are
  `ProceduresCpp` and the translations of AbstractFFTs, FourierTools,
  SpecialFunctions and Statistics. This needs ReactiveKernels 0.2.346.

## 0.1.1

- Exports `cpp_wasm_runtime`, `cpp_library`, `cpp_library_tools` and `CppBuildError`.
  Needs ReactiveKernels 0.2.308.

## 0.1.0

- The package exists. It loads ReactiveKernels, whose generator it names, and
  declares the functions another package may use or add methods to. The
  generator's files are still in ReactiveKernels and move here later; the names
  stay.
