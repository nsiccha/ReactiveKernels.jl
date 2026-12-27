# C++ shared arrays and tuples

An ordinary Julia helper often writes an array it is given and returns it, or
returns a tuple of numbers and arrays. Both translate as they are written
(ReactiveKernelsCpp 0.1.11+ for `runtime=:exceptions`, the default).

```@example cppshared
using ReactiveKernels, ReactiveKernelsCpp

@traceable function plus_one!(out, x)
    for k in eachindex(x)
        out[k] = x[k] + 1
    end
    out
end
@traceable function twice_the_first(x)
    out = similar(x, length(x))
    v = plus_one!(out, x)
    out[1] = out[1] + x[1]
    out[1] + v[1]
end
@traceable first_and_shifted(x) = (x[1], length(x), plus_one!(similar(x), x))
@kernel helpers(x::Vector{Float64}) = begin
    total = twice_the_first(x)
    parts = first_and_shifted(x)
end
total_source = cpp_source(helpers; want=:total, name=:helper_total)
twice_the_first([2.0, 3.0])
```

After `v = plus_one!(out, x)` both names hold one array, as in Julia. A write
through either is read through both, whichever path of the helper returned.
`copy(out)` gives an array of its own.

## What the default runtime refuses

Its arrays are `std::vector`s, and a second name is a C++ reference to one. So
it must know while translating that two names hold the same array. It raises
`CppEmissionError` for

- a name that holds one array on one path and another on the next, such as
  `v = flag ? out : zeros(n)`, or a helper that returns either;
- a new array for a name while a second name holds its first one:
  `v = plus_one!(out, x); out = zeros(n)`. Give the new array a new name;
- a new tuple for a name in a later operand of an expression that reads the
  first one, where that holds an array: `f(t, (t = (zeros(n), 1.0); 2.0))`.

A tuple takes over an array that nothing else reads later. Of any other array it
holds a copy, where Julia's shares. Reading the tuple after a write to that
array, and writing the tuple's array, are therefore refused. Write the array
before you make the tuple, or put `copy(x)` in it.

`runtime=:portable` shares arrays by handle and translates all of these.

## Return a tuple

One tuple or named tuple of numbers, vectors and matrices returns through the
[records of the portable runtime](cpp-aggregate.md):

```@example cppshared
parts_source = cpp_source(helpers; want=:parts, name=:helper_parts)
print(cpp_header(parts_source))
```

The inputs are the numbers and vectors this runtime takes, as fields of the
input record. You own each output buffer and set its `data` and `capacity`. A
null `data` with a `capacity` of 0 asks for the length. Every buffer is checked
before anything is written, so a call that throws leaves the record and all
buffers as they were. It throws `std::length_error` for a capacity that is too
small and `std::invalid_argument` for a null record or for buffers that overlap
each other or the record.

```@example cppshared
host = raw"""
#include <cassert>
#include <vector>
int main() {
  const std::vector<double> x{2, 3};
  helper_parts_inputs in{{x.data(), 2}};
  helper_parts_outputs out{};
  helper_parts(&in, &out);                       // asks for the length
  std::vector<double> y(out.rk_parts.item_3.length);
  out.rk_parts.item_3.data = y.data();
  out.rk_parts.item_3.capacity = 2;
  helper_parts(&in, &out);
  assert(out.rk_parts.item_1 == 2 && out.rk_parts.item_2 == 2 && y[0] == 3 && y[1] == 4);
  assert(helper_total(x.data(), 2) == 10);
}
"""
mktempdir() do directory
    file, program = joinpath(directory, "host.cpp"), joinpath(directory, "host")
    write(file, total_source * parts_source * host)
    compiler = something(Sys.which("c++"), Sys.which("clang++"))
    run(`$compiler -std=c++17 $file -o $program`)
    run(`$program`)
end
(; tuple_returned=true)
```

Several WANTs, a matrix alone and a tuple that holds an array of arrays need
`runtime=:portable`.
