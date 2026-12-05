module CppResultStorageTests

# How many times one portable C++ call holds an array it returns
# (docs/src/cpp-aggregate.md). The record ABI publishes an owned result from
# the call's own storage and snapshots only a borrowed one, a view of an input
# that an output buffer may reuse. Peaks are measured by wrapping the shared
# library's own `malloc`/`free`.

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source

# An owned result: the call fills its own storage.
@kernel result_filled(n::Int64, x::Float64) = begin
    result = begin
        b = zeros(n)
        for i in 1:n
            b[i] = x * i
        end
        (b, x)
    end
end

# A borrowed result: the input itself, so an output may not alias it unseen.
@kernel result_passthrough(v::Vector{Float64}, x::Float64) = begin
    result = (v, x)
end

const MALLOC_SHIM = raw"""
#include <cstddef>
#include <cstdint>
extern "C" {
void* __real_malloc(size_t); void __real_free(void*);
static size_t rk_result_live = 0, rk_result_high = 0;
__attribute__((visibility("hidden"))) void* __wrap_malloc(size_t n) {
  size_t* p = static_cast<size_t*>(__real_malloc(n + 16));
  if (!p) return nullptr;
  p[0] = n; rk_result_live += n;
  if (rk_result_live > rk_result_high) rk_result_high = rk_result_live;
  return reinterpret_cast<char*>(p) + 16;
}
__attribute__((visibility("hidden"))) void __wrap_free(void* q) {
  if (!q) return;
  size_t* p = reinterpret_cast<size_t*>(static_cast<char*>(q) - 16);
  rk_result_live -= p[0]; __real_free(p);
}
int64_t rk_result_peak(void) {
  size_t high = rk_result_high; rk_result_high = rk_result_live;
  return static_cast<int64_t>(high);
}
}
"""

# The records of both kernels: inputs `{int64_t n | vector v; double x}`,
# outputs `{{double* data; int64_t capacity; int64_t length}; double item_2}`.
struct FilledInputs; n::Int64; x::Float64; end
struct PassthroughInputs; data::Ptr{Float64}; length::Int64; x::Float64; end
mutable struct PairOutputs; data::Ptr{Float64}; capacity::Int64; length::Int64; item_2::Float64; end

@testset "Portable record ABI holds an owned result once" begin
    sources = [cpp_source(result_filled; want = :result, name = :result_filled, runtime = :portable),
               cpp_source(result_passthrough; want = :result, name = :result_passthrough, runtime = :portable)]
    # Every array result is readied by the same runtime call, which copies a
    # borrowed handle only; nothing is copied unconditionally at publication.
    @test all(s -> occursin("rk_cpp::abi_stage(rk_context, std::get<0>", s), sources)
    @test !any(s -> occursin("? rk_cpp::copy(rk_context, std::get<", s), sources)
    compiler = Sys.which("c++")
    measured = Sys.islinux()
    compiler === nothing && @test_skip "a C++17 compiler is needed for portable result storage checks"
    measured || @test_skip "peak storage is measured where the linker wraps malloc (Linux)"
    compiler === nothing || mktempdir() do dir
        file, library = joinpath(dir, "results.cpp"), joinpath(dir, "results." * Libdl.dlext)
        write(file, join(sources, "\n") * (measured ? MALLOC_SHIM : ""))
        wrap = measured ? ["-Wl,--wrap=malloc,--wrap=free"] : String[]
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file $wrap -o $library`)
        handle = Libdl.dlopen(library)
        try
            peak = measured ? Libdl.dlsym(handle, :rk_result_peak) : C_NULL
            filled = Libdl.dlsym(handle, :result_filled)
            passthrough = Libdl.dlsym(handle, :result_passthrough)
            measured && ccall(peak, Int64, ())
            for n in (1, 1000, 100_000)
                destination = fill(-1.0, n)
                outputs = PairOutputs(pointer(destination), n, 0, 0.0)
                status = GC.@preserve destination ccall(filled, Cint,
                    (Ref{FilledInputs}, Ref{PairOutputs}), Ref(FilledInputs(n, 0.5)), outputs)
                @test status == 0
                @test outputs.length == n && outputs.item_2 == 0.5
                @test destination == 0.5 .* (1:n)
                # One owned vector of n doubles, plus its owner node: the
                # result is no longer copied a second time to publish it.
                measured && @test 8n <= ccall(peak, Int64, ()) < 8n + 64
            end
            for n in (1, 1000, 100_000)
                v, destination = collect(1.0:n), fill(-1.0, n)
                outputs = PairOutputs(pointer(destination), n, 0, 0.0)
                status = GC.@preserve v destination ccall(passthrough, Cint,
                    (Ref{PassthroughInputs}, Ref{PairOutputs}), Ref(PassthroughInputs(pointer(v), n, 2.0)), outputs)
                @test status == 0 && destination == v && outputs.item_2 == 2.0
                # A borrowed result is still snapshot once before publication.
                measured && @test 8n <= ccall(peak, Int64, ()) < 8n + 64
            end
            # An output may reuse the input buffer it returns: the snapshot keeps it.
            for n in (3, 1000)
                v = collect(1.0:n)
                outputs = PairOutputs(pointer(v), n, 0, 0.0)
                status = GC.@preserve v ccall(passthrough, Cint,
                    (Ref{PassthroughInputs}, Ref{PairOutputs}), Ref(PassthroughInputs(pointer(v), n, 2.0)), outputs)
                @test status == 0 && v == 1.0:n
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
