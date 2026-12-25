"""
Compiles C++ entries to WebAssembly while the documentation is built, with the
wasi-sdk that `Artifacts.toml` pins. Its first use downloads it, about 190 MB.
"""
module WebAssembly

using Pkg.Artifacts: ensure_artifact_installed

"""
    compile(path, source, shim)

One module at `path` from the C++ `source` of the entries and the C `shim` of
`cpp_wasm_bindings`, with SIMD. It imports nothing.
"""
function compile(path, source, shim)
    sdk = only(readdir(ensure_artifact_installed("wasi_sdk", joinpath(@__DIR__, "Artifacts.toml")); join = true))
    target = ["--target=wasm32-wasip1", "-O3"]
    mktempdir() do dir
        unit, exports, object = joinpath.(dir, ("unit.cpp", "shim.c", "shim.o"))
        write(unit, source)
        write(exports, shim)
        run(`$(joinpath(sdk, "bin", "clang")) $target -c $exports -o $object`)
        run(`$(joinpath(sdk, "bin", "clang++")) $target -msimd128 -std=c++17 -fno-exceptions
            -nostartfiles -Wl,--no-entry $unit $object -o $path`)
    end
    path
end

end
