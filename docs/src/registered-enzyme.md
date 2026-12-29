# Faults of registered Enzyme

This page lists wrong derivatives and errors that we saw with registered versions of Enzyme.

## Near the ends of the floating-point range

With registered Enzyme, a derivative near the ends of the floating-point range can be wrong without an error. `benchmark/repro_enzyme_slopes_at_range_ends.jl` shows this in plain Julia, without ReactiveKernels. It takes the derivative in `s` of `(y / s)^2`, `y / s / s * c` and `y / s / c` in 22 cases. With Enzyme 0.13.234, 17 of them came out as `NaN`, infinite or zero on Julia 1.12.7, and 16 on Julia 1.10.12, where the exact derivative is finite and not zero. One example is `(y / s)^2` at `y = 1e160`, `s = 1e10`. At `y = 2`, `s = 1.3` the derivative was right. The fault is in Enzyme: its `dogfood` line got all 22 right on both, at `4bd0df98` with libEnzyme build `3b3f43a9` on Julia 1.12.7 and at `450d6d98` with build `f534cd91` on 1.10.12. No other registered version was run with this program, and where the errors begin is not known.

## Arrays that are filled or made anew

A program may fill a stored array when the lengths agree and make a new array otherwise. In `benchmark/repro_enzyme_new_or_filled_array.jl`, the examples `one_step` and `two_steps` both gave wrong gradients without an error when the stored arrays were empty on Julia 1.12.7 with registered Enzyme 0.13.234. `two_steps` also gave a wrong value. With three entries stored and five needed, both printed the right result before their processes ended with a segmentation fault. On Julia 1.10.12 with registered Enzyme 0.13.233, all six changes of length in these two raised `EnzymeRuntimeActivityError`. We ran them once on each version.

With bounds checks on (`--check-bounds=yes`), Enzyme 0.13.240 on Julia 1.12.7 stops with a `BoundsError` in the five rows of `one_step`, `two_steps` and `scaled` that need a longer array than the stored one. The only step of `scaled` is `b[1] .* r` with constant `r`. The derivative tries to write past the end of the stored array. Without these checks a wrong write can go unseen. The `dogfood` line of Enzyme gives all twelve rows of the file right at `ec4822d26`.

We also saw the process stop when a gradient prepared with `prepare_nonallocating` was called with matrices of different sizes, for two kernels: one computes `y = x ./ 2`, the other makes a list of the halved columns of `x`. That was on Julia 1.12.7 with registered Enzyme 0.13.234, once for each kernel on ReactiveKernels 0.2.417 and once on 0.2.414. On 0.2.414 with the `dogfood` line of Enzyme (library `3b3f43a9`), the same program made 84 calls for each kernel, and all values and gradients were right.

## Vectors that grow with `push!`

On Julia 1.10, a gradient through a vector that grows with `push!` can be wrong without an error. The smallest case in `benchmark/repro_enzyme_vector_push.jl` is `s = [x[1]^2]; push!(s, x[2]^2); s[1] + 3s[2]`: the derivative in `x[1]` came out as 0, and `2x[1]` is right. On Julia 1.10, four of the six functions in that file gave wrong gradients with Enzyme 0.13.233, 0.13.238 and 0.13.239 (the first two on 1.10.14, the last on 1.10.12). On Julia 1.12.7 the same four were right with all three versions, but a function that keeps its numbers in a `Vector{Any}` stopped with an `IllegalTypeAnalysisException`. The one function whose vector has its length from the start was right in all six runs. No other registered version was run. The fault is in Enzyme: its `dogfood` line got all six right on both Julia versions, at `997c1cc0` with libEnzyme build `26c3539c` on 1.10.12 and at `450d6d98` with build `f534cd91` on 1.12.7.

## Loops over a triangle

On Julia 1.12, a gradient through a double loop over a triangle, `for r in 1:k, c in r:k`, can be wrong without an error. We saw it where the loop reads a tuple and the program compares the tuple's length with `k` first, so that the compiler knows how often the loops run. **Your own code can have such a loop.** `benchmark/repro_enzyme_triangle_of_known_length.jl` shows it with Enzyme alone, for a sum over `r` of (a sum over `c`)²:

- **What is wrong:** the value is right. The slopes miss exactly the contributions with `c >= r + 2`.
- **At which length:** at single ones, with right ones on both sides. Of 1 to 10, the loop over `x[p[c]] - h[p[c]]` failed at 6, the same with weights at 5, and the form of our stored fit at 4.
- **Versions:** wrong with registered Enzyme 0.13.239, 0.13.240 and 0.13.242 on Julia 1.12.7. Everything was right on Julia 1.10, with 0.13.240 on 1.10.12 and with 0.13.242 on 1.10.14, and with Enzyme's `dogfood` line at `450d6d98` on Julia 1.10.12 and 1.12.7.
- **It does not show with `--check-bounds=yes`,** which `Pkg.test` sets: with that flag the same file was right at every length on Julia 1.12.7 with 0.13.242. Test such a loop without the flag.
- **If your code has such a loop:** run that file with your versions, and compare each slope of your loop with exact ones at every length that you use, as `slopes` does there. For the form of our stored fit, two changes gave right slopes at every length from 1 to 10: no comparison of the length in front, or every number looked up once in front of the loops.

In ReactiveKernels before 0.2.455, a normal density with bound data and four coefficients as separate numbers met this, where its sum of squares came from the stored fit. With one density over 2,000 rows, one slope was off by 0.4 %. Since 0.2.455 the dense fit looks each coefficient up once for up to 63 separate numbers. With 64 or more it keeps the previous calculation. When their distances from the fit have one type and there are at most 16, it writes out the triangle. Larger fits, distances of different types and coefficients in a vector still use loops. There is also a triangular loop for several gathered coefficients (`b[group]`) beside shared ones. `test_fit_slopes.jl` compares each `Float64` slope with its exact reference for 1 to 32 coefficients, separate or in a vector, for 63, 64, 79, 80 and 101 separate numbers in reversed order, and for 13 combinations of gathered and shared coefficients. This does not repair Enzyme.

## Reordering a long tuple

On Julia 1.12.7 with registered Enzyme 0.13.240, a sum of squares can have the right value and silently lose slopes when the program reorders a tuple of 64 or more distances. In `benchmark/repro_enzyme_permuted_squares.jl`, reversing 64 entries gave zero for the first two slopes instead of 1/64 and 2/64. Each distance is a `Float64` even with `Float32` inputs because the centre is stored in `Float64`.

The effect depends on what the program does with the tuple. In `benchmark/repro_enzyme_long_permutation.jl` the reordered distances enter a triangular product. With 79 entries in reverse order all slopes were right. With 80, one was zero instead of 1371. With 101, 22 were zero. Enzyme's `dogfood` line at `ec4822d26` with library `566631ff6` got all 340 slopes of this second example right. These checks cover the examples and versions named here.

## Plate cells that find their indices with a passed function

On Julia 1.10, the gradient of some plate cells throws with registered Enzyme 0.13.238 and 0.13.239. Their values are right, and no gradient came out wrong. Two errors occur:

- `EnzymeRuntimeActivityError`, where all of this holds: the kernel makes the rows of the plate itself, the data is bound, the array is computed, as `u[2:9]` or `2 .* u`, and the cell sums over it with a generator whose indices come from a function passed in the `bindings` of `kernel_from_expr`. An example is `sum(field[at(a, r, j)]^2 for j in slots(a, r); init = 0.0)` with `rows = eachindex(a)`, `field = u[2:9]` and `at` or `slots` passed. These gradients were right before ReactiveKernels 0.2.438, which computes only the entries that such a cell reads. With functions of the module instead, this example threw before as well. It is right with `field = view(u, 2:9)`.
- `AssertionError: Enzyme internal error addr13 load doesn't keep offset 0`, only where Julia runs with `--check-bounds=yes`, as `Pkg.test` runs it. With 0.2.438, 8 of 98 test runs stopped this way, five of the 49 cells in them, for example `sum(scale(v[a[r][j]]) for j in 1:2; init = 0.0)` with `scale` passed. Without the flag all eight were right, and with the code before 0.2.438 they were right with it too.

Version 0.13.238 was run on Julia 1.10.12 and 1.10.14, the second error only on 1.10.14, and version 0.13.239 on 1.10.14. Julia 1.12 and later were not run. The fault is in Enzyme: its `dogfood` line got all of these gradients right on Julia 1.10.12, at `09ef422c` with libEnzyme build `1db67a44`.

## A `BoundsError` in a gradient

In a separate run on Julia 1.12.7 with registered Enzyme 0.13.234, three of 30 cases stopped with a `BoundsError` while computing a gradient. All three were among the 12 cases using a prepared non-allocating kernel.
