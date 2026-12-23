# C++ arrays with three axes

`cpp_source` translates an `Array{T,3}` of numbers inside a kernel, in both
runtimes: the derivative of a matrix, a stack of matrices, a table over three
indices. It continues [C++ arrays](cpp-arrays.md), whose rules for vectors and
matrices hold here too.

| Form | What it gives |
| --- | --- |
| `zeros(m, n, k)`, `ones`, `fill`, `Array{T,3}(undef, m, n, k)`, `similar(A)`, `copy(A)` | a fresh array |
| `[f(a, b, c) for a in as, b in bs, c in cs]` | a fresh array, one axis per iterator |
| `reshape(x, m, n, k)`, with one `:` | the vector's or matrix's elements at three axes |
| `reshape(A, m * n, k)`, `vec(A)` | the elements at one or two axes |
| `A[i, j, k]`, `A[l]` | one element, by position or by its place in column order |
| `A[:, :, k]`, `A[i, :, k]`, `A[:, 1:n, k]` | a copy: a matrix, a vector or an array of the kept axes |
| `A[i, :, :] = M`, `A[:, j, :] .+= M` | a write into an array the kernel owns |
| `size(A)`, `size(A, d)`, `axes(A, d)`, `length(A)` | the extents, read at run time |

Broadcasts, `sum`, `maximum` and a loop over the elements take such an array as
they take a matrix. Extents are runtime integers and may be 0. Elements lie in
Julia's column order, so `reshape(A, m * n, k)` reads a derivative as a matrix
without moving anything. Errors are Julia's: a position outside the array is
status 3 and a shape that does not fit is status 1.

A [method](procedures.md) may read, replace and add to slices along each of the
three axes, and an open call may return such an array beside others.

These raise `CppEmissionError`:

- An input or output of the C++ function with three axes. Pass a vector or a
  matrix and `reshape` it inside the kernel.
- A record that holds one, in the exception runtime, which holds no array in a
  record. The portable runtime does.
- Two positions, as in `A[i, j]`, and arrays with four or more axes.
