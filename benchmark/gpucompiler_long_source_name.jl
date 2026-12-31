# Backend-only reproducer; no ReactiveKernels dependency.
# GPUCompiler 2.33.0 and later look up every relative source name of the code they
# compile in Julia's `base` directory with `isfile` (`resolve_source_paths!` in its
# `src/debug.jl`). `isfile` throws when `stat` rejects the name, so compiling a function
# whose source name has 256 bytes or more fails with
# `IOError: stat(...): name too long (ENAMETOOLONG)`. Enzyme compiles through
# GPUCompiler, so a gradient of such a function fails the same way.
# RK names the source of each generated statement after the statement's label. Until
# GPUCompiler is repaired, `_source_scope` in `packages/ReactiveKernels/src/ad_cost.jl`
# bounds that name at 240 bytes, which shortens long labels in cost profiles.
# Read with GPUCompiler 2.33.3 on Julia 1.12.7 with Enzyme 0.13.243 (registered) and on
# Julia 1.10.12 with Enzyme 0.13.234 (dogfood 7d485997c): the 256-byte name fails in
# both. GPUCompiler 2.32.0 compiles both names. Reported as
# Enzyme/snags/gpucompiler-synt-4eaefd73.
# Run in an environment with Enzyme:
#     julia --project=<environment> benchmark/gpucompiler_long_source_name.jl

using Enzyme

const GPUCompiler = Enzyme.Compiler.GPUCompiler

# The same function twice, under source names of 255 and 256 bytes.
include_string(@__MODULE__, "short_name(x) = x * x", "a"^255)
include_string(@__MODULE__, "long_name(x) = x * x", "a"^256)

let failed = 0
    println("SOURCENAME Enzyme ", pkgversion(Enzyme), ", GPUCompiler ", pkgversion(GPUCompiler), ", Julia ", VERSION)
    for f in (short_name, long_name)
        bytes = ncodeunits(String(only(methods(f)).file))
        outcome = try
            string(Enzyme.autodiff(Reverse, f, Active(2.0))[1][1])
        catch err
            err isa Base.IOError && err.code == Base.UV_ENAMETOOLONG || rethrow()
            failed += 1
            "IOError ENAMETOOLONG  WRONG"
        end
        println("SOURCENAME ", f, ", source name of ", bytes, " bytes: slope of x * x at 2.0 is ", outcome, ", right 4.0")
    end
    println("SOURCENAME ", failed, " of 2 fail")
end
