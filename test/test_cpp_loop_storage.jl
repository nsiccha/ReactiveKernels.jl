module CppLoopStorageTests

# The portable runtime frees each loop iteration's temporaries as the next
# iteration begins, keeping what the loop carries: peak storage of one call
# follows the values an iteration keeps live, not the number of iterations
# (docs/src/cpp.md, "Portable status and storage"). Each kernel below is run
# at a few iterations and at many; the many-iteration call may allocate more
# calls, never more live storage beyond its output.

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source

# An array local an authored `while` loop rebinds every iteration.
@kernel storage_while(x::Vector{Float64}, n::Int64) = begin
    result = begin
        y = x .+ 0.0
        i = 0
        while i < n
            y = y .+ 1.0
            i = i + 1
        end
        sum(y)
    end
end

# A `for` loop whose odd iterations leave by `continue` after an
# iteration-local temporary.
@kernel storage_continue(x::Vector{Float64}, n::Int64) = begin
    result = begin
        y = x .+ 0.0
        for i in 1:n
            z = y .* 2.0
            if isodd(i)
                y = z .- y
                continue
            end
            y = y .+ 1.0
        end
        sum(y)
    end
end

# A carried alias of the previous iteration's value stays readable.
@kernel storage_alias(x::Vector{Float64}, n::Int64) = begin
    result = begin
        y = x .+ 0.0
        previous = y
        i = 0
        while i < n
            previous = y
            y = y .+ 1.0
            i = i + 1
        end
        sum(y) + 2.0 * sum(previous)
    end
end

# An inner loop rebinds a local of the outer loop's scope.
@kernel storage_nested(x::Vector{Float64}, n::Int64) = begin
    result = begin
        y = x .+ 0.0
        total = 0.0
        for i in 1:n
            for j in 1:3
                y = y .* 0.5 .+ 1.0
            end
            total += sum(y)
        end
        total
    end
end

# A tuple local carries an array beside a scalar.
@kernel storage_tuple(x::Vector{Float64}, n::Int64) = begin
    result = begin
        state = (x .+ 0.0, 0.0)
        i = 0
        while i < n
            state = (state[1] .+ 1.0, state[2] + 1.0)
            i += 1
        end
        sum(state[1]) + state[2]
    end
end

# A `while` condition that allocates.
@kernel storage_condition(x::Vector{Float64}, n::Int64) = begin
    result = begin
        y = x .+ 0.0
        while sum(y .* 0.0) < n
            y = y .+ 1.0
            n = n - 1
        end
        sum(y)
    end
end

# A scan whose step replaces an array carry.
@kernel storage_scan(x::Vector{Float64}, v::Vector{Float64}) = begin
    ys = scan(x; init = v .+ 0.0) do carry, item
        next = carry .+ item
        (next, sum(next))
    end
    total = sum(ys)
end

# A plate whose cell allocates.
@kernel storage_plate(x::Vector{Float64}, v::Vector{Float64}) = begin
    ys = plate(x, Ref(v)) do item, v
        sum(v .* item)
    end
    total = sum(ys)
end

# A generator reduction whose body allocates.
@traceable storage_generator_sum(x, v) = sum(sum(v .* item) for item in x)
@kernel storage_generator(x::Vector{Float64}, v::Vector{Float64}) = begin
    total = storage_generator_sum(x, v)
end

# A loop of scalars allocates nothing, so it keeps its code: no mark, no release.
@kernel storage_scalar(x::Vector{Float64}, n::Int64) = begin
    result = begin
        s = 0.0
        i = 0
        while i < n
            s += x[1] * i
            i += 1
        end
        s
    end
end

# Counts the shared library's own `malloc`/`free` (linked with
# `--wrap=malloc,--wrap=free`): `rk_storage_peak` returns the peak live bytes
# since its previous call.
const MALLOC_SHIM = raw"""
#include <cstddef>
#include <cstdint>
extern "C" {
void* __real_malloc(size_t); void __real_free(void*);
static size_t rk_storage_live = 0, rk_storage_high = 0;
__attribute__((visibility("hidden"))) void* __wrap_malloc(size_t n) {
  size_t* p = static_cast<size_t*>(__real_malloc(n + 16));
  if (!p) return nullptr;
  p[0] = n; rk_storage_live += n;
  if (rk_storage_live > rk_storage_high) rk_storage_high = rk_storage_live;
  return reinterpret_cast<char*>(p) + 16;
}
__attribute__((visibility("hidden"))) void __wrap_free(void* q) {
  if (!q) return;
  size_t* p = reinterpret_cast<size_t*>(static_cast<char*>(q) - 16);
  rk_storage_live -= p[0]; __real_free(p);
}
int64_t rk_storage_peak(void) {
  size_t high = rk_storage_high; rk_storage_high = rk_storage_live;
  return static_cast<int64_t>(high);
}
int64_t rk_storage_live_bytes(void) { return static_cast<int64_t>(rk_storage_live); }
}
"""

@testset "Portable C++ loops release each iteration's storage" begin
    counted = (storage_while, storage_continue, storage_alias, storage_nested,
               storage_tuple, storage_condition)
    data = (storage_scan, storage_plate, storage_generator)
    names = Symbol[]
    sources = String[]
    for (i, spec) in enumerate(counted)
        push!(names, Symbol(:storage_counted_, i))
        push!(sources, cpp_source(spec; want = :result, name = names[end], runtime = :portable))
    end
    for (i, spec) in enumerate(data)
        push!(names, Symbol(:storage_data_, i))
        push!(sources, cpp_source(spec; want = :total, name = names[end], runtime = :portable))
    end
    # Each loop marks the call storage before it and releases to that mark.
    @test all(s -> occursin("rk_cpp::release_to(rk_context, rk_loop_mark", s), sources)
    @test occursin(r"release_to\(rk_context, rk_loop_mark\w*, rk__y\);", sources[1])
    @test occursin(r"release_to\(rk_context, rk_loop_mark\w*, rk__previous, rk__y\);", sources[3])
    @test occursin(r"release_to\(rk_context, rk_loop_mark\w*, rk_carry\);", sources[7])
    @test !occursin("rk_loop_mark", cpp_source(storage_scalar; want = :result, name = :storage_scalar, runtime = :portable))
    # A broadcast whose elements are scalar arithmetic gets none either.
    @test count("rk_loop_mark", sources[1]) == 3
    # The exception runtime's vectors free themselves.
    @test !occursin("release_to", cpp_source(storage_while; want = :result, name = :storage_default))
    compiler = Sys.which("c++")
    measured = Sys.islinux()
    compiler === nothing && @test_skip "a C++17 compiler is needed for portable loop storage checks"
    measured || @test_skip "peak storage is measured where the linker wraps malloc (Linux)"
    compiler === nothing || mktempdir() do dir
        file, library = joinpath(dir, "storage.cpp"), joinpath(dir, "storage." * Libdl.dlext)
        write(file, join(sources, "\n") * (measured ? MALLOC_SHIM : ""))
        wrap = measured ? ["-Wl,--wrap=malloc,--wrap=free"] : String[]
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file $wrap -o $library`)
        handle = Libdl.dlopen(library)
        try
            peak = measured ? Libdl.dlsym(handle, :rk_storage_peak) : C_NULL
            live = measured ? Libdl.dlsym(handle, :rk_storage_live_bytes) : C_NULL
            output = Ref(0.0)
            d = 1000
            x = collect(range(0.25, 1.0; length = d))
            for (i, spec) in enumerate(counted)
                f = Libdl.dlsym(handle, names[i])
                native = prepare(spec; want = :result)
                peaks = Int64[]
                for n in (0, 20, 200)
                    measured && ccall(peak, Int64, ())
                    @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Int64, Ref{Cdouble}), x, d, n, output) == 0
                    @test output[] ≈ native(x, n)
                    measured && push!(peaks, ccall(peak, Int64, ()))
                    measured && @test ccall(live, Int64, ()) == 0
                end
                # Without the release, 200 iterations keep about 200 vectors.
                measured && @test peaks[3] == peaks[2]
            end
            v = collect(range(0.5, 1.5; length = d))
            for (j, spec) in enumerate(data)
                f = Libdl.dlsym(handle, names[length(counted) + j])
                native = prepare(spec; want = :total)
                peaks = Int64[]
                for n in (20, 200)
                    items = collect(range(0.0, 0.1; length = n))
                    measured && ccall(peak, Int64, ())
                    @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        items, n, v, d, output) == 0
                    @test output[] ≈ native(items, v)
                    measured && push!(peaks, ccall(peak, Int64, ()))
                    measured && @test ccall(live, Int64, ()) == 0
                end
                # A scan's or plate's own output grows by one number per item.
                measured && @test peaks[2] <= peaks[1] + 8 * (200 - 20)
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
