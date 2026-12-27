module CppLoopStorageTests

# The portable runtime frees each loop iteration's temporaries as the next
# iteration begins, keeping what the loop carries: peak storage of one call
# follows the values an iteration keeps live, not the number of iterations
# (docs/src/cpp-workspace.md, "Storage within a call"). Each kernel below is run
# at a few iterations and at many; the many-iteration call may allocate more
# calls, never more live storage beyond its output.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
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

# Each vector feeds two recipes. Its last reader makes the next vector,
# so a cell needs storage for just two vectors at a time.
@kernel storage_chain(x::Vector{Float64}, v::Vector{Float64}) = begin
    ys = plate(x, Ref(v)) do item, v
        a = v .+ item
        sa = sum(a)
        b = a .+ sa
        sb = sum(b)
        c = b .+ sb
        sc = sum(c)
        d = c .+ sc
        sd = sum(d)
        e = d .+ sd
        se = sum(e)
        f = e .+ se
        sum(f)
    end
    total = sum(ys)
end

# Even a step with just a scalar result can leave a vector behind.
@kernel storage_reductions(x::Vector{Float64}, v::Vector{Float64}) = begin
    a = sum(v .+ sum(x))
    b = sum(v .+ a)
    c = sum(v .+ b)
    total = sum(v .+ c)
end

# The only surviving reference to the first allocation is an interior view.
# A later allocation of the same size must not overwrite it.
@kernel storage_view(x::Vector{Float64}, v::Vector{Float64}) = begin
    a = v .+ sum(x)
    tail = view(a, 2:length(a))
    b = a .* 2.0
    c = b .+ sum(b)
    total = sum(tail) + sum(c)
end

# A generator reduction whose body allocates.
@traceable storage_generator_sum(x, v) = sum(sum(v .* item) for item in x)
@kernel storage_generator(x::Vector{Float64}, v::Vector{Float64}) = begin
    total = storage_generator_sum(x, v)
end

# A generator reduction whose body assigns an array of the function around it,
# and a comprehension that does: each step frees the array it replaces.
@traceable function storage_generator_carried_sum(x, n)
    y = x .+ 0.0
    sum((y = y .* 0.5 .+ 1.0; y[1] * i) for i in 1:n; init = 0.0) + sum(y)
end
@kernel storage_generator_carried(x::Vector{Float64}, n::Int64) = begin
    result = storage_generator_carried_sum(x, n)
end
@traceable function storage_comprehension_carried_sum(x, v)
    y = v .+ 0.0
    ys = [(y = y .* 0.5 .+ item; y[1]) for item in x]
    sum(ys) + sum(y)
end
@kernel storage_comprehension_carried(x::Vector{Float64}, v::Vector{Float64}) = begin
    total = storage_comprehension_carried_sum(x, v)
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

# Counts the shared library's own allocations (including the workspace
# itself, made with calloc): `rk_storage_peak` returns the peak live bytes
# since its previous call.
const MALLOC_SHIM = raw"""
#include <cstddef>
#include <cstdint>
#include <cstring>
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
__attribute__((visibility("hidden"))) void* __wrap_calloc(size_t n, size_t size) {
  if (size && n > SIZE_MAX / size) return nullptr;
  void* p = __wrap_malloc(n * size);
  return p ? std::memset(p, 0, n * size) : nullptr;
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
               storage_tuple, storage_condition, storage_generator_carried)
    data = (storage_scan, storage_plate, storage_generator, storage_comprehension_carried)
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
    @test occursin(r"release_to\(rk_context, rk_loop_mark\w*, rk_carry\);", sources[length(counted) + 1])
    @test occursin(r"release_to\(rk_context, rk_loop_mark\w*, rk_y\);", sources[length(counted)])
    @test occursin(r"release_to\(rk_context, rk_loop_mark\w*, rk_comprehension_value\w*, rk_y\);", sources[end])
    @test !occursin("rk_loop_mark", cpp_source(storage_scalar; want = :result, name = :storage_scalar, runtime = :portable))
    # A broadcast whose elements are scalar arithmetic gets none either.
    @test count("rk_loop_mark", sources[1]) == 3
    # The exception runtime's vectors free themselves.
    @test !occursin("release_to", cpp_source(storage_while; want = :result, name = :storage_default))
    plans = ((:storage_chain, storage_chain, 2), (:storage_reductions, storage_reductions, 1),
             (:storage_view, storage_view, nothing))
    for (name, spec, _) in plans
        push!(sources, cpp_entry(spec; want = :total, name).source)
    end
    compiler = Sys.which("c++")
    measured = Sys.islinux()
    compiler === nothing && @test_skip "a C++17 compiler is needed for portable loop storage checks"
    measured || @test_skip "peak storage is measured where the linker wraps malloc (Linux)"
    compiler === nothing || mktempdir() do dir
        file, library = joinpath(dir, "storage.cpp"), joinpath(dir, "storage." * Libdl.dlext)
        write(file, join(sources, "\n") * (measured ? MALLOC_SHIM : ""))
        wrap = measured ? ["-Wl,--wrap=malloc,--wrap=calloc,--wrap=free"] : String[]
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
            for (name, spec, blocks) in plans
                native = prepare(spec; want = :total)
                f = Libdl.dlsym(handle, Symbol(name, :_ws))
                new = Libdl.dlsym(handle, Symbol(name, :_workspace_new))
                free = Libdl.dlsym(handle, Symbol(name, :_workspace_free))
                w = ccall(new, Ptr{Cvoid}, ())
                @test w != C_NULL
                try
                    for n in (0, 1, 5), width in (0, 1, d)
                        items, row = x[1:n], v[1:width]
                        expected = native(items, row)
                        for workspace in (w, C_NULL)
                            @test ccall(f, Cint, (Ptr{Cvoid}, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                workspace, items, n, row, width, output) == 0
                            @test output[] ≈ expected
                        end
                        @test items == x[1:n] && row == v[1:width]
                    end
                    # The workspace keeps every block it has acquired. At d = 1000
                    # each vector occupies an 8192-byte block. Allow for small
                    # arrays, including the plate output, and workspace overhead.
                    if measured && blocks !== nothing
                        @test blocks * sizeof(v) <= ccall(live, Int64, ()) < (blocks + 1) * sizeof(v)
                    end
                finally
                    ccall(free, Cvoid, (Ptr{Cvoid},), w)
                end
                measured && @test ccall(live, Int64, ()) == 0
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "Portable C++ gradients through reused plan storage" begin
    (; clang, opt, plugin) = cpp_library_tools()
    if any(isnothing, (clang, opt, plugin)) || !Sys.islinux()
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools (Linux)"
    else
        source = cpp_source(storage_chain; want = :total, name = :chain, runtime = :portable, gradient = :v)
        native = prepare(storage_chain; want = :total)
        Libdl.dlopen(cpp_library(source)) do handle
            f = Libdl.dlsym(handle, :chain_gradient_ws)
            new = Libdl.dlsym(handle, :chain_workspace_new)
            free = Libdl.dlsym(handle, :chain_workspace_free)
            w = ccall(new, Ptr{Cvoid}, ())
            @test w != C_NULL
            try
                for (n, d) in ((1, 3), (5, 9), (0, 3), (1, 0), (2, 5))
                    x, v = collect(Float64, 1:n), fill(0.125, d)
                    output, dv = Ref(NaN), fill(NaN, d)
                    @test ccall(f, Cint, (Ptr{Cvoid}, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                        Ref{Cdouble}, Ptr{Cdouble}), w, x, n, v, d, output, dv) == 0
                    @test output[] ≈ native(x, v)
                    # Each of the five updates multiplies the sum by 1 + d.
                    @test dv ≈ fill(n * (1.0 + d)^5, d)
                end
            finally
                ccall(free, Cvoid, (Ptr{Cvoid},), w)
            end
        end
    end
end

# A nest `depth` loops deep whose every level carries a local some iterations
# leave borrowed: loop l rebinds y(l-1), defined outside it, to the input.
function borrowed_nest(name, depth)
    inner = "y$(depth-1) = i$(depth) > 2 ? y$(depth-1) .* 0.5 .+ 1.0 : x"
    for level in depth:-1:1
        head = level == depth ? "" : "y$(level) = y$(level-1) .+ 0.0\n"
        tail = level == depth ? "" : "\ny$(level-1) = i$(level) > 2 ? y$(level-1) .+ sum(y$(level)) : x"
        inner = "for i$(level) in 1:n\n$(head)$(inner)$(tail)\nend"
    end
    Core.eval(@__MODULE__, Meta.parse("""
    @kernel $name(x::Vector{Float64}, n::Int64) = begin
        result = begin
            y0 = x .+ 0.0
            $inner
            sum(y0)
        end
    end"""))
end
borrowed_nest(:nest_borrowed, 3)
borrowed_nest(:nest_deep, 16)

# Demotions that cause one another across the loops of a nest: once the second
# inner loop leaves `b` borrowed, the first one's `a` may be `b`, so `a` is
# borrowed too, at both inner heads and at the outer one.
@kernel nest_chain(x::Vector{Float64}, n::Int64) = begin
    result = begin
        a = x .+ 0.0
        b = x .+ 0.0
        total = 0.0
        for i in 1:n
            for j in 1:2
                a = j > 1 ? b : a .+ 1.0
            end
            for k in 1:2
                b = k > 1 ? x : b .* 0.5
            end
            total += sum(a) + sum(b)
        end
        total
    end
end

# A nest settles in passes of its outermost loop, each lowering every loop once
# (todo `06s4lpg`): settling loop by loop lowered the innermost loop of
# `nest_deep` 2^16 times.
@testset "Portable C++ loop nests settle in passes of their outermost loop" begin
    elapsed = @elapsed deep = cpp_source(nest_deep; want = :result, name = :nest_deep, runtime = :portable)
    @test elapsed < 10
    @test count("for (const int64_t", deep) == 16
    specs = (nest_borrowed, nest_chain)
    names = [:nest_borrowed, :nest_chain]
    sources = [cpp_source(spec; want = :result, name, runtime = :portable) for (spec, name) in zip(specs, names)]
    compiler = Sys.which("c++")
    compiler === nothing && @test_skip "a C++17 compiler is needed for portable loop nest checks"
    compiler === nothing || mktempdir() do dir
        file, library = joinpath(dir, "nests.cpp"), joinpath(dir, "nests." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            for (spec, name) in zip(specs, names)
                f = Libdl.dlsym(handle, name)
                native = prepare(spec; want = :result)
                for n in 0:4, x0 in ([1.25, -0.5], [0.5, 2.0, -1.0])
                    x, output = copy(x0), Ref(NaN)
                    @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Int64, Ref{Cdouble}), x, length(x), n, output) == 0
                    @test output[] ≈ native(copy(x0), n)
                    # No iteration writes the input it may have borrowed.
                    @test x == x0
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
