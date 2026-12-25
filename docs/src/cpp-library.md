# Compile C++ entries into a library

`cpp_library(source)` compiles the text of [`cpp_source`](cpp.md) into a shared
library and returns its path (ReactiveKernels 0.2.308 and later). A kernel without
a gradient needs a C++17 compiler:

```@example cpplibrary
using ReactiveKernels, ReactiveKernelsCpp, Libdl

@kernel scaled_energy(s::Float64, x::Vector{Float64}) = begin
    energy = 0.5 * s * sum(abs2, x)
end
source = cpp_source(scaled_energy; want = :energy, name = :scaled_energy, runtime = :portable)
library = Libdl.dlopen(cpp_library(source))
x, energy = [1.0, 2.0], Ref(0.0)
status = ccall(Libdl.dlsym(library, :scaled_energy), Cint,
    (Float64, Ptr{Float64}, Int64, Ref{Float64}), 3.0, x, length(x), energy)
status, energy[]
```

`source` can be several entries joined together, with C++ of your own between
them. Compiler flags go to `flags`, such as `["-isystem", eigen_include]` for
[linear algebra](cpp-linear-algebra.md), and linker flags to `link_flags`. For
code of `runtime = :exceptions` pass `exceptions = true`.

## With a gradient

A source with `gradient = ...` ([C++ gradient entries](cpp-gradient.md)) also needs
Enzyme's plugin for LLVM, and the clang and `opt` of the same LLVM version.
`cpp_library_tools()` returns the three it finds:

| Tool | Environment variable | Default |
| --- | --- | --- |
| `clang` | `RK_CPP_ENZYME_CLANG` | `clang++-21` |
| `opt` | `RK_CPP_ENZYME_OPT` | `opt-21` |
| `plugin` | `RK_CPP_ENZYME_PLUGIN` | none |

A tool that is not there is `nothing`, so a test can skip on
`any(isnothing, cpp_library_tools())`. Options of the plugin go to `enzyme_flags`.
`["-enzyme-pool-allocations=caller"]` ([C++ gradient entries](cpp-gradient.md))
also needs `flags = ["-DRK_CPP_ENZYME_POOL"]`.

`cpp_library` then runs four programs. To build without Julia, run the same ones:

```text
clang++-21 -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm kernel.cpp -o kernel.ll
opt-21 -load-pass-plugin=LLVMEnzyme-21.so -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S kernel.ll -o kernel.enzyme.ll
opt-21 '-passes=default<O2>' kernel.enzyme.ll -o kernel.bc
clang++-21 -O2 kernel.bc -shared -fPIC -o kernel.so
```

`preserve-nvvm` makes the registered functions external while Enzyme reads them,
and `preserve-nvvm-end` makes them internal again. Without it, each file defines
them as strong symbols, so two exported files do not link into one library.

Clang's default for bitcode is `-O0`, which gives unoptimized machine code from
optimized bitcode: a gradient of a 50-element chain took 2.6 µs that way and 0.7 µs
with `-O2`.

## When a build fails

A program that is missing or fails is a `CppBuildError` with the commands and their
output. `cpp_library(source; dir)` keeps the files of the build in the directory
`dir`: the C++, the LLVM IR before and after Enzyme's pass, and the log. Give each
library in one directory its own `name`. `Libdl.dlopen` returns a library that is
already open under the same path, so a second build there would run the first one's
code.
