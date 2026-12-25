module CppResultStorageTests

# How many times one portable C++ call holds an array it returns. The record
# ABI publishes an owned result from the call's own storage, and a borrowed
# one, a view of an input, from that input; it copies a borrowed one only
# where an output buffer overlaps it (docs/src/cpp-aggregate.md). Storage only one name holds passes on at that
# name's last read, so a kernel copying a fresh workspace writes it in place
# (docs/src/cpp-workspace.md). Peaks are measured by wrapping the shared
# library's own `malloc`, `calloc` and `free`.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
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

# A callee that copies its port before writing it, as a kernel must when its
# caller may read the port again.
@kernel transfer_fill(buf::Vector{Float64}, x::Float64) = begin
    result = begin
        b = copy(buf)
        for i in 1:length(b)
            b[i] = x * i
        end
        b
    end
end
# A callee that reads its port again after the copy: the port stays intact.
@kernel transfer_reread(buf::Vector{Float64}, x::Float64) = begin
    result = begin
        b = copy(buf)
        b[1] = x
        (b, sum(buf))
    end
end

# A fresh workspace read once hands its storage to the callee's copy.
@kernel transfer_computed(n::Int64, x::Float64) = begin
    result = begin
        v = transfer_fill(zeros(n), x)
        (v, sum(v))
    end
end
@kernel transfer_checked(n::Int64, x::Float64) = begin
    result = begin
        d = n
        if d < 1
            throw(ArgumentError("n must be positive"))
        end
        (transfer_fill(zeros(d), x), x)
    end
end
@kernel transfer_named(n::Int64, x::Float64) = begin
    result = begin
        w = zeros(n)
        (transfer_fill(w, x), x)
    end
end

# The copy stays where the workspace is read again: after the call, on every
# iteration of a loop the workspace was made before, or by the callee itself.
@kernel transfer_read_after(n::Int64, x::Float64) = begin
    result = begin
        w = zeros(n)
        v = transfer_fill(w, x)
        (v, sum(w))
    end
end
@kernel transfer_looped(n::Int64, x::Float64) = begin
    result = begin
        w = zeros(n)
        s = 0.0
        for k in 1:3
            s += sum(transfer_fill(w, x * k))
        end
        (w, s)
    end
end
@kernel transfer_callee_reads(n::Int64, x::Float64) = begin
    result = begin
        p = transfer_reread(zeros(n), x)
        (p[1], p[2])
    end
end
# A callee returning the written copy under its port's name, as a resolved
# method's kernel does: the field name is no read of the port.
@kernel transfer_field(buf::Vector{Float64}, x::Float64) = begin
    result = begin
        b = copy(buf)
        for i in 1:length(b)
            b[i] = x * i
        end
        (buf = b, total = sum(b))
    end
end
@kernel transfer_fielded(n::Int64, x::Float64) = begin
    result = transfer_field(zeros(n), x)
end
# A workspace that is its own plan recipe, read by one other recipe.
@kernel transfer_recipe(n::Int64, x::Float64) = begin
    w = zeros(n)
    result = (transfer_fill(w, x), x)
end
@kernel transfer_recipe_reread(n::Int64, x::Float64) = begin
    w = zeros(n)
    result = (transfer_fill(w, x), sum(w))
end
# A single vector result, which the exception runtime's pointer ABI returns.
@kernel transfer_vector(n::Int64, x::Float64) = begin
    result = transfer_fill(zeros(n), x)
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
// A compiler may fuse an allocation and its zero fill into `calloc`.
__attribute__((visibility("hidden"))) void* __wrap_calloc(size_t k, size_t n) {
  void* p = __wrap_malloc(k * n);
  if (p) __builtin_memset(p, 0, k * n);
  return p;
}
int64_t rk_result_peak(void) {
  size_t high = rk_result_high; rk_result_high = rk_result_live;
  return static_cast<int64_t>(high);
}
}
"""

# The records: inputs `{int64_t n | vector v; double x}`, outputs
# `{{double* data; int64_t capacity; int64_t length}; double item_2}` (or the
# same fields under a named tuple's names).
struct SizeInputs; n::Int64; x::Float64; end
struct VectorInputs; data::Ptr{Float64}; length::Int64; x::Float64; end
mutable struct PairOutputs; data::Ptr{Float64}; capacity::Int64; length::Int64; item_2::Float64; end

# Kernels taking `(n, x)` and returning `(vector, scalar)`: how many copies
# their source keeps, and how many vectors of `n` doubles one call holds.
const TRANSFERS = (transfer_computed = (0, 1), transfer_checked = (0, 1),
                   transfer_named = (0, 1), transfer_recipe = (0, 1), transfer_fielded = (0, 1),
                   transfer_read_after = (1, 2), transfer_looped = (1, 2),
                   transfer_callee_reads = (1, 2), transfer_recipe_reread = (1, 2))
const SPECS = (; result_filled, result_passthrough, transfer_computed, transfer_checked,
               transfer_named, transfer_recipe, transfer_fielded, transfer_read_after, transfer_looped,
               transfer_callee_reads, transfer_recipe_reread)

copies(source) = count("rk_cpp::copy(rk_context", source)

# Calls a record-ABI function whose outputs are one vector and one scalar.
function record_call(f, inputs::I, destination) where {I}
    outputs = PairOutputs(pointer(destination), length(destination), 0, 0.0)
    status = GC.@preserve destination ccall(f, Cint, (Ref{I}, Ref{PairOutputs}), Ref(inputs), outputs)
    status, outputs
end

@testset "Portable C++ result storage" begin
    sources = Dict(name => cpp_source(spec; want = :result, name, runtime = :portable) for (name, spec) in pairs(SPECS))
    # Every array result is readied by the same runtime call, which copies a
    # borrowed handle only; nothing is copied unconditionally at publication.
    @test all(name -> occursin("rk_cpp::abi_stage(rk_context, std::get<0>", sources[name]),
              (:result_filled, :result_passthrough))
    @test !any(s -> occursin("? rk_cpp::copy(rk_context, std::get<", s), values(sources))
    # The callee's copy is emitted exactly where the workspace is read again.
    for (name, (kept, _)) in pairs(TRANSFERS)
        @test copies(sources[name]) == kept
    end
    # A workspace the kernel also returns keeps the callee's copy.
    @test copies(cpp_source(transfer_recipe; want = (:result, :w), name = :transfer_wanted,
                            runtime = :portable)) == 1
    # The exception runtime keeps every copy.
    @test copies(cpp_source(transfer_vector; want = :result, runtime = :portable)) == 0
    @test occursin("rk_cpp::copy(", cpp_source(transfer_vector; want = :result))

    compiler = Sys.which("c++")
    measured = Sys.islinux()
    compiler === nothing && @test_skip "a C++17 compiler is needed for portable result storage checks"
    measured || @test_skip "peak storage is measured where the linker wraps malloc (Linux)"
    compiler === nothing || mktempdir() do dir
        file, library = joinpath(dir, "results.cpp"), joinpath(dir, "results." * Libdl.dlext)
        write(file, join(values(sources), "\n") * (measured ? MALLOC_SHIM : ""))
        wrap = measured ? ["-Wl,--wrap=malloc,--wrap=free,--wrap=calloc"] : String[]
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file $wrap -o $library`)
        handle = Libdl.dlopen(library)
        try
            peak = measured ? Libdl.dlsym(handle, :rk_result_peak) : C_NULL
            measured && ccall(peak, Int64, ())
            call(name, inputs, destination) = record_call(Libdl.dlsym(handle, name), inputs, destination)
            # One owned vector of n doubles, plus its owner node: the result is
            # no longer copied a second time to publish it.
            for n in (1, 1000, 100_000)
                destination = fill(-1.0, n)
                status, outputs = call(:result_filled, SizeInputs(n, 0.5), destination)
                @test status == 0 && outputs.length == n && outputs.item_2 == 0.5
                @test destination == 0.5 .* (1:n)
                measured && @test 8n <= ccall(peak, Int64, ()) < 8n + 64
            end
            # A borrowed result that no output buffer overlaps is published
            # straight from the input it reads, with no copy.
            for n in (1, 1000, 100_000)
                v, destination = collect(1.0:n), fill(-1.0, n)
                status, outputs = GC.@preserve v call(:result_passthrough, VectorInputs(pointer(v), n, 2.0), destination)
                @test status == 0 && destination == v && outputs.item_2 == 2.0 && v == 1.0:n
                measured && @test ccall(peak, Int64, ()) < 64
            end
            # An output may reuse the input buffer it returns: that buffer
            # already holds the result, so it is neither copied nor written.
            for n in (3, 1000)
                v = collect(1.0:n)
                status, outputs = GC.@preserve v call(:result_passthrough, VectorInputs(pointer(v), n, 2.0), v)
                @test status == 0 && v == 1.0:n && outputs.length == n
                measured && @test ccall(peak, Int64, ()) < 64
            end
            # An output buffer that overlaps the input at another offset gets
            # the input's values from a snapshot taken before it is written.
            for n in (3, 1000)
                v = collect(1.0:(n + 1))
                outputs = PairOutputs(pointer(v) + sizeof(Float64), n, 0, 0.0)
                status = GC.@preserve v ccall(Libdl.dlsym(handle, :result_passthrough), Cint,
                    (Ref{VectorInputs}, Ref{PairOutputs}), Ref(VectorInputs(pointer(v), n, 2.0)), outputs)
                @test status == 0 && outputs.length == n
                @test v == [1.0; 1.0:n]
                measured && @test 8n <= ccall(peak, Int64, ()) < 8n + 64
            end
            measured && ccall(peak, Int64, ())
            # A handed-over workspace gives the values native evaluation gives,
            # and the call holds one vector where it held two.
            for (name, (_, held)) in pairs(TRANSFERS), n in (1, 1000, 100_000)
                expected = prepare(SPECS[name]; want = :result)(n, 0.5)
                destination = fill(-1.0, n)
                status, outputs = call(name, SizeInputs(n, 0.5), destination)
                @test status == 0 && outputs.length == n
                @test destination == expected[1] && outputs.item_2 == expected[2]
                measured && @test held * 8n <= ccall(peak, Int64, ()) < held * 8n + 128
            end
            # The checked shape still refuses its bad size before allocating.
            status, _ = call(:transfer_checked, SizeInputs(0, 0.5), Float64[])
            @test status != 0
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
