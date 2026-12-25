# Graph inspection

Use `visualize` to inspect dependencies and the recipes selected by a plan. Print `code_expr` when the question concerns the emitted Julia program.

## Plan view

The graph below contains a value and its square. Selecting only the square retains the dependency on the value.

```@example inspection
using ReactiveKernels
using Main.Tutorials

@kernel shifted_square(x, shift) = begin
    value = x + shift
    squared = value^2
    return squared
end

selected = plan(shifted_square)
Tutorials.html(visualize(selected))
```

The visualization is generated from the current plan, so it changes whenever the plan does. A supplied intermediate input changes the plan boundary, so its producing recipe is no longer needed for that selection.

## Generated expression

Print the actual expression returned by the prepared callable. Removing line annotations from a copy improves readability without changing the displayed operations.

```@example inspection
prepared = prepare(shifted_square; have=:value, want=:squared)
Tutorials.generated(prepared)
```

`string(code_expr(kernel))` is Julia syntax (0.2.317 and later), so an editor or
a formatter can read it. It is there to be read, not run: an object the program
holds, such as an input check, is `$(QuoteNode(…))` around what `show` prints for
it.

The callable's output checks that the selected boundary consumes the supplied intermediate directly.

```@example inspection
prepared(4.0)
```

## Programs of plate cells

`prepare` writes the cell of a plate into the kernel's own expression. When the
cells return arrays, `prepare_nonallocating` compiles the cell as a kernel of
its own with its own buffers, and `code_expr(kernel)` shows only the call.
`code_expr(kernel; cells = true)` returns `(; program, cells)`, which adds the
cells' programs. It accepts either kind of kernel (0.2.24 and later).

The cell below passes a row of a transposed matrix to a function that only reads
it. Both preparations give the function a view of the matrix, not a copy, which
the cell's program shows.

```@example inspection
using MutatingFunctions

function weighted(row, x)
    out = zeros(length(x))
    for i in eachindex(x), w in row
        out[i] += w * w * x[i]
    end
    out
end
@kernel rows_in_place(A::Matrix{Float64}, block::Vector{Int},
                      points::Vector{Vector{Float64}}) = begin
    rows = transpose(A)
    field = plate(block, points) do b, x
        row = rows[b, :]
        weighted(row, x)
    end
    total = sum(sum, field)
end
cell_inputs = ([1.0 2.0; 3.0 4.0], [1, 2, 1], [[0.5, 1.0], [2.0, 0.1], [0.3, 0.2]])
by_row = prepare_nonallocating(rows_in_place, cell_inputs...)
shown = code_expr(by_row; cells = true)
@assert by_row(cell_inputs...) ≈ sum(sum(weighted(cell_inputs[1][:, b], x))
                                    for (b, x) in zip(cell_inputs[2], cell_inputs[3]))
@assert occursin("_readonly_slice", string(shown.cells))
print(Base.remove_linenums!(deepcopy(only(shown.cells).program)))
```

Preparation proves this from the functions' compiled code. A row that is
written, kept or returned, a row given to a function that can tell a view from a
copy, a row read by a comprehension, a row with a declared type
(`row::Vector{Float64} = A[b, :]`) and a row of bound data are still copied.

`prepare_nonallocating` also reads a row of a dense matrix in place.
Copying each row into a buffer the cells reuse allocates nothing, but a
reverse gradient may then have to save the other arrays a cell reads, such as a
matrix all cells multiply by, once per cell. A strided row of a dense matrix
that a `@simd` loop reads is the exception: a long one is copied into that
buffer, because the loop runs faster over contiguous memory, and a short one is
read in place. The cell's program holds both reads. When the plate's shared
operands decide the length of every such row, as in `A[b, :]` of a matrix all
cells share, and the cells have no other buffers, the plate chooses once per
call. It reads all rows in place if each has fewer than 32 entries for the
value or fewer than 48 entries for the gradient. Otherwise each cell chooses
how to read its rows for the value, and the gradient copies them.

Set `RK_READONLY_SLICES=0` in the environment while preparing to compare with
the program that copies every row.

`dot_source` and `save_visualization` support exported graph views; see the [reference](api.md) for formats and keyword arguments. A saved view describes the plan that produced it and does not update when a different plan is prepared.

The [bound-regression example](bound-regression.md) places a generated dependency view beside its source, runtime outputs and numerical checks.
