# C++ results of unknown size

This guide continues [C++ source](cpp.md) and [C++ workspaces](cpp-workspace.md).
The caller of a portable entry allocates the buffers of a vector, matrix or
nested result. If it does not know their sizes, a
[length query](cpp.md#Portable-status-interface) answers them, but evaluates the
entry, and the call that fills the buffers evaluates it again.

Each portable entry `name` with such a result therefore has two more functions
(ReactiveKernelsCpp 0.1.40):

- `name_hold(workspace, ...)` evaluates the entry, writes the sizes and keeps the
  result in the workspace. It takes the inputs of `name`, then `int64_t* length`
  for a vector, or the output record of a [record entry](cpp-aggregate.md) with
  null buffers of capacity 0. It also writes the numbers of the record.
- `name_take(workspace, ...)` copies the result into buffers. It takes the output
  arguments of `name`.

The [R and JavaScript bindings](cpp-bindings.md) call them. This host allocates a
result of unknown length after the only evaluation:

```@example cppresultsizes
using ReactiveKernels, ReactiveKernelsCpp

@kernel positive_part(x::Vector{Float64}) = begin
    kept = x[findall(>(0.0), x)]
end
source = cpp_source(positive_part; want = :kept, name = :positive_part, runtime = :portable)
host = raw"""
#include "positive_part.h"
#include <vector>
int main() {
    const double x[] = {0.5, -1.0, 2.0};
    rk_cpp_workspace* workspace = positive_part_workspace_new();
    int64_t n = 0;
    if (positive_part_hold(workspace, x, 3, &n) != 0) return 1;
    std::vector<double> kept(n);
    if (positive_part_take(workspace, kept.data(), n, &n) != 0) return 2;
    positive_part_workspace_free(workspace);
    return n == 2 && kept[0] == 0.5 && kept[1] == 2.0 ? 0 : 3;
}
"""
compiler = Sys.which("c++")
compiler === nothing && error("this example requires a C++17 compiler")
mktempdir() do directory
    write(joinpath(directory, "positive_part.cpp"), source)
    write(joinpath(directory, "positive_part.h"), cpp_header(source))
    write(joinpath(directory, "host.cpp"), host)
    executable = joinpath(directory, "host")
    run(`$compiler -std=c++17 $(joinpath(directory, "positive_part.cpp")) $(joinpath(directory, "host.cpp")) -o $executable`)
    run(`$executable`)
end
print(cpp_header(source))
```

Keep the input arrays in place and unchanged until `name_take` returns. A result
can read them, for example if it is a view or the entry returns an input.

A workspace keeps one result. Other entries can use the workspace in between. The
result stays until `name_take` has copied it, another `name_hold` replaces it, or
the workspace is freed. If `name_take` fails, for example with status 6 for a
buffer that is too small, the result also stays, and the call can be repeated.

`name_take` returns status 1 if the workspace keeps no result of this entry.
`name_hold` needs a workspace and returns status 5 without one. The other
[statuses](cpp.md#Portable-status-interface) are those of `name`.
