module CppWorkspaceTests
# Caller-owned workspaces of portable C++ entries (src/cpp_entry.jl):
# `name_ws(workspace, ...)` takes a call's arrays, its derivative-rule tapes
# and, in a gradient entry, Enzyme's shadows of them from the caller's
# workspace and gives them back there, so a repeated call allocates nothing of
# its own; `name(...)` is `name_ws(NULL, ...)`. The library's own `malloc`,
# `calloc`, `realloc` and `free` are counted by wrapping them at link time
# (Linux). The gradient checks run where `RK_CPP_ENZYME_PLUGIN` names an LLVM
# 21 Enzyme plugin, as in test_cpp_gradient_entry.jl, which for the record
# entry (a constant matrix, an allocated array) is one with the fix for Enzyme
# snag `static-enzyme-se-cda84616`. With Enzyme's pool, a repeated gradient
# allocates nothing: the per-thread pool of `-enzyme-pool-allocations`, or the
# workspace's own of `-enzyme-pool-allocations=caller` (libEnzyme `58f5a678`
# or later), which the exported C checks also cover where `RK_CPP_CBE` names
# llvm-cbe.
using ReactiveKernels, Test, Libdl

# Arrays made by the call, one pair per loop iteration (freed by the loop's
# `release_to`) and one per element inside it.
@kernel ws_arrays(q::Vector{Float64}, s::Float64) = begin
    lp = begin
        v = 0.0
        for i in 1:length(q)
            c = [q[i] * s, q[i]]
            v += c[1] * c[2] + sum(q .* c[1])
        end
        v
    end
end
# The record ABI: a data matrix times the active vector.
@kernel ws_record(q::Vector{Float64}, basis::Matrix{Float64}, s::Float64) = begin
    lp = begin
        noise = basis * q
        t = 0.0
        for i in 1:length(noise)
            t += noise[i] * noise[i]
        end
        -0.5 * s * t
    end
end

# A port whose C name would be the entry's workspace parameter.
@kernel ws_port(workspace::Float64) = begin
    y = 2.0 * workspace
end

struct WsVector
    data::Ptr{Float64}
    length::Int64
end
struct WsMatrix
    data::Ptr{Float64}
    rows::Int64
    cols::Int64
end
struct WsRecordInputs
    q::WsVector
    basis::WsMatrix
    s::Float64
end
mutable struct WsRecordOutputs
    lp::Float64
end

# The library's malloc-family calls and frees, counted through `--wrap`. A
# `realloc` of a live block releases it, so it counts as a free as well:
# without a pool, Enzyme grows a loop's caches with `realloc`.
const COUNTER = raw"""
#include <cstddef>
#include <cstdint>
extern "C" {
void* __real_malloc(size_t); void* __real_calloc(size_t, size_t); void* __real_realloc(void*, size_t);
void __real_free(void*);
int64_t rk_ws_allocations = 0, rk_ws_frees = 0;
__attribute__((visibility("hidden"))) void* __wrap_malloc(size_t n) { ++rk_ws_allocations; return __real_malloc(n); }
__attribute__((visibility("hidden"))) void* __wrap_calloc(size_t k, size_t n) { ++rk_ws_allocations; return __real_calloc(k, n); }
__attribute__((visibility("hidden"))) void* __wrap_realloc(void* p, size_t n) { ++rk_ws_allocations; if (p) ++rk_ws_frees; return __real_realloc(p, n); }
__attribute__((visibility("hidden"))) void __wrap_free(void* p) { if (p) ++rk_ws_frees; __real_free(p); }
}
"""
const WRAP = "-Wl,--wrap=malloc,--wrap=free,--wrap=calloc,--wrap=realloc"

# The library's allocator calls (allocations, frees) during `f()`; `handle`
# is the open library.
function counted(f, handle)
    allocations = Ptr{Int64}(Libdl.dlsym(handle, :rk_ws_allocations))
    frees = Ptr{Int64}(Libdl.dlsym(handle, :rk_ws_frees))
    a, b = unsafe_load(allocations), unsafe_load(frees)
    f()
    unsafe_load(allocations) - a, unsafe_load(frees) - b
end

value(f, q, s) = (out = Ref(NaN); status = ccall(f, Cint, (Ptr{Float64}, Int64, Float64, Ref{Float64}), q, length(q), s, out); (status, out[]))
value_ws(f, w, q, s) = (out = Ref(NaN); status = ccall(f, Cint, (Ptr{Cvoid}, Ptr{Float64}, Int64, Float64, Ref{Float64}), w, q, length(q), s, out); (status, out[]))
function record_ws(f, w, q, B, s)
    inputs = Ref(WsRecordInputs(WsVector(pointer(q), length(q)), WsMatrix(pointer(B), size(B)...), s))
    outputs = Ref(WsRecordOutputs(NaN))
    status = GC.@preserve q B ccall(f, Cint, (Ptr{Cvoid}, Ref{WsRecordInputs}, Ref{WsRecordOutputs}), w, inputs, outputs)
    status, outputs[].lp
end

# The same status, value and derivatives of a gradient call, bit for bit.
same_bits(a, b) = a[1] == b[1] && a[2] === b[2] && reinterpret(UInt64, a[3]) == reinterpret(UInt64, b[3]) && a[4] === b[4]
# What exported C may leave to the platform: the C allocator and memory
# functions, and thread-local storage of a shared object. The C compiler adds
# the linker's `_GLOBAL_OFFSET_TABLE_` and, where its stack protector is on by
# default (Ubuntu's gcc), `__stack_chk_fail`. Where `_FORTIFY_SOURCE` is on by
# default at -O2 (Ubuntu's gcc again), it calls a memory function's checked
# form when it sees the destination's size, as for a copy into a block just
# allocated. None of these comes from the source.
const EXPORTED_C_SYMBOLS = Set(["malloc", "calloc", "realloc", "free", "memcpy", "memmove", "memset", "__tls_get_addr",
    "_GLOBAL_OFFSET_TABLE_", "__stack_chk_fail", "__memcpy_chk", "__memmove_chk", "__memset_chk"])

const SIZES = (7, 3, 0, 7, 50, 1)
# `n` points from -1.5 to 2.0; one point is 0.75.
points(n) = n == 1 ? [0.75] : collect(range(-1.5, 2.0; length = n))

@testset "portable C++ workspaces" begin
    arrays = cpp_source(ws_arrays; want = :lp, name = :wsa, runtime = :portable)
    record = cpp_source(ws_record; want = :lp, name = :wsb, runtime = :portable)
    for (name, source) in ((:wsa, arrays), (:wsb, record))
        header = cpp_header(source)
        @test occursin("typedef struct rk_cpp_workspace rk_cpp_workspace;", header)
        @test occursin("int $(name)_ws(rk_cpp_workspace* rk_workspace, ", header)
        @test occursin("rk_cpp_workspace* $(name)_workspace_new(void);\nvoid $(name)_workspace_free(rk_cpp_workspace* rk_workspace);", header)
        # The call's context holds the workspace, and the entry without one passes none.
        @test occursin("rk_cpp::context rk_context{0, nullptr, rk_workspace};", source)
        @test occursin("  return $(name)_ws(nullptr, ", source)
        @test !occursin("std::malloc(owner_header", source)
    end
    # A port named `workspace` keeps its own name.
    port = cpp_source(ws_port; want = :y, name = :wsp, runtime = :portable)
    @test occursin("int wsp(double rk_workspace_2, double* rk_result_data);", cpp_header(port))

    compiler = Sys.which("c++")
    measured = Sys.islinux()
    if compiler === nothing || !measured
        @test_skip "allocations are counted where a C++17 compiler and the linker's --wrap are available (Linux)"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "workspace.cpp"), joinpath(dir, "workspace." * Libdl.dlext)
            write(file, arrays * record * COUNTER)
            run(`$compiler -std=c++17 -O2 -fPIC -shared -fno-exceptions $file $WRAP -o $library`)
            # The library exports the entries and none of the workspace functions.
            exported = filter(l -> occursin(r" T ", l), readlines(`nm -D --defined-only $library`))
            @test sort!([split(l)[end] for l in exported]) ==
                sort!(vec([n * suffix for n in ("wsa", "wsb"), suffix in ("", "_ws", "_workspace_new", "_workspace_free")]))
            handle = Libdl.dlopen(library)
            try
                wsa, wsa_ws = Libdl.dlsym(handle, :wsa), Libdl.dlsym(handle, :wsa_ws)
                wsb_ws = Libdl.dlsym(handle, :wsb_ws)
                new, free = Libdl.dlsym(handle, :wsa_workspace_new), Libdl.dlsym(handle, :wsa_workspace_free)
                native = prepare(ws_arrays; want = :lp)
                lifetime = counted(handle) do
                    w = ccall(new, Ptr{Cvoid}, ())
                    @test w != C_NULL
                    # The same values, bit for bit, through one workspace and without one.
                    for n in SIZES
                        q = points(n)
                        @test value(wsa, q, 1.25) === value_ws(wsa_ws, w, q, 1.25) === value_ws(wsa_ws, C_NULL, q, 1.25)
                        @test value(wsa, q, 1.25)[2] ≈ native(q, 1.25) rtol = 1e-14
                    end
                    q = points(50)
                    # Without a workspace every array is a `malloc` and a `free`; with
                    # one, a repeated call reuses the blocks the last one gave back.
                    plain = counted(() -> foreach(_ -> value(wsa, q, 1.25), 1:10), handle)
                    @test plain[1] == plain[2] > 0
                    @test counted(() -> foreach(_ -> value_ws(wsa_ws, w, q, 1.25), 1:10), handle) == (0, 0)
                    # A larger call takes what it lacks once.
                    big = points(4000)
                    first_call = counted(() -> value_ws(wsa_ws, w, big, 1.25), handle)
                    @test first_call[1] > 0 && first_call[2] == 0
                    @test counted(() -> foreach(_ -> value_ws(wsa_ws, w, big, 1.25), 1:3), handle) == (0, 0)
                    @test value_ws(wsa_ws, w, big, 1.25) === value(wsa, big, 1.25)
                    # A record entry shares the workspace; an error gives its blocks back.
                    B = [0.5 -1.0 2.0; 1.5 0.25 -0.5; -2.0 1.0 0.75; 0.1 0.2 0.3]
                    q3 = [0.3, -1.2, 0.8]
                    good = record_ws(wsb_ws, C_NULL, q3, B, 1.5)
                    @test good[1] == 0
                    @test good[2] ≈ -0.75 * sum(abs2, B * q3) rtol = 1e-14
                    @test record_ws(wsb_ws, w, q3, B, 1.5) === good
                    bad = record_ws(wsb_ws, w, [1.0, 2.0], B, 1.5)
                    @test bad[1] != 0 && bad === record_ws(wsb_ws, C_NULL, [1.0, 2.0], B, 1.5)
                    @test counted(() -> foreach(_ -> record_ws(wsb_ws, w, q3, B, 1.5), 1:5), handle) == (0, 0)
                    @test record_ws(wsb_ws, w, q3, B, 1.5) === good
                    # Freeing the workspace frees every block it kept, and itself.
                    ccall(free, Cvoid, (Ptr{Cvoid},), w)
                    ccall(free, Cvoid, (Ptr{Cvoid},), C_NULL)
                end
                @test lifetime[1] == lifetime[2] > 0
            finally
                Libdl.dlclose(handle)
            end
        end
    end

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing || !measured
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools (Linux)"
        return
    end
    gradients = cpp_source(ws_arrays; want = :lp, name = :wsg, runtime = :portable, gradient = (:q, :s))
    @test occursin("int wsg_gradient_ws(rk_cpp_workspace* rk_workspace, const double* rk_q_data, int64_t rk_q_size, " *
        "double rk_s, double* rk_result_data, double* rk_q_gradient, double* rk_s_gradient);", cpp_header(gradients))
    # The helper Enzyme differentiates takes the workspace, as its own shadow.
    @test occursin("__enzyme_autodiff_rk_gradient((void*)rk_wsg_gradient_call, RK_CPP_ENZYME_POOL_ARGUMENTS(rk_workspace) " *
        "enzyme_dup, rk_workspace, rk_workspace, ", gradients)
    # Under RK_CPP_ENZYME_POOL the workspace keeps Enzyme's pool from its
    # first gradient call on.
    @test occursin("#define RK_CPP_ENZYME_POOL_ARGUMENTS(ws) enzyme_pool, rk_cpp_enzyme_pool(ws),", gradients)
    @test occursin("ws->derivative_pool = __enzyme_pool_create();", gradients)
    # A source without a gradient entry names no pool function of Enzyme's.
    @test !occursin("__enzyme_pool", cpp_source(ws_arrays; want = :lp, name = :wsv, runtime = :portable))
    # Static Enzyme learns what the workspace functions are from the runtime.
    @test occursin("__enzyme_allocation_like_rk_cpp_workspace_take[4]", gradients)
    @test occursin("{(void*)&rk_cpp::workspace_give, (void*)\"free\"}", gradients)
    # A record entry's gradient takes the workspace as well.
    record_gradient = cpp_source(ws_record; want = :lp, name = :wsrg, runtime = :portable, gradient = (:q, :s))
    @test occursin("int wsrg_gradient_ws(rk_cpp_workspace* rk_workspace, const wsrg_inputs* rk_inputs, " *
        "double* rk_result_data, double* rk_q_gradient, double* rk_s_gradient);", cpp_header(record_gradient))
    mktempdir() do dir
        file = joinpath(dir, "gradients.cpp")
        write(file, gradients * record_gradient * COUNTER)
        ll = joinpath(dir, "p.ll")
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        libraries = Pair{String,String}[]
        # The caller's pool is the workspace's under RK_CPP_ENZYME_POOL.
        pool_ll = joinpath(dir, "pool.ll")
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -DRK_CPP_ENZYME_POOL -S -emit-llvm $file -o $pool_ll`)
        function build(option, ll = ll)
            e, o = joinpath(dir, "e$option.ll"), joinpath(dir, "o$option.bc")
            ok = success(pipeline(`$opt -load-pass-plugin=$plugin $(isempty(option) ? String[] : [option]) -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $e`;
                stderr = joinpath(dir, "enzyme$option.log")))
            ok || return nothing
            run(`$opt -passes=default\<O2\> $e -o $o`)
            library = joinpath(dir, "gradients$option." * Libdl.dlext)
            run(`$clang -shared -fPIC $o $WRAP -o $library`)
            library
        end
        library = build("")
        library === nothing && error("static Enzyme failed:\n" * read(joinpath(dir, "enzyme.log"), String))
        # Enzyme makes the registered workspace functions external while it
        # reads them; `preserve-nvvm-end` makes them internal again, so two
        # such libraries or exported files do not both define them.
        @test !any(l -> occursin(r"workspace_(take|give)", l), readlines(`nm -D --defined-only $library`))
        push!(libraries, "off" => library)
        pooled = build("-enzyme-pool-allocations")
        pooled === nothing ? @test_skip("the plugin has no -enzyme-pool-allocations (libEnzyme e1fb0f5d or later)") :
            push!(libraries, "thread" => pooled)
        caller = build("-enzyme-pool-allocations=caller", pool_ll)
        caller === nothing ? @test_skip("the plugin has no -enzyme-pool-allocations=caller (libEnzyme 58f5a678 or later)") :
            push!(libraries, "caller" => caller)
        # The exported C, without a pool and with the caller's: plain C that
        # gcc and clang compile at gnu17, calling no allocator but malloc's
        # family and no glibc extension (`malloc_usable_size`,
        # `__cxa_thread_atexit_impl`). Each file defines Enzyme's pool
        # functions weak, so two of them link into one library.
        cbe, python, gcc = get(ENV, "RK_CPP_CBE", ""), Sys.which("python3"), Sys.which("gcc")
        if caller === nothing || isempty(cbe) || python === nothing || gcc === nothing
            @test_skip "the exported C needs the caller's pool, RK_CPP_CBE, python3 and gcc"
        else
            unit, counter = joinpath(dir, "unit.cpp"), joinpath(dir, "counter.o")
            write(unit, gradients * record_gradient)
            write(joinpath(dir, "counter.cpp"), COUNTER)
            run(`$clang -O2 -fPIC -c $(joinpath(dir, "counter.cpp")) -o $counter`)
            cc = something(Sys.which("clang-21"), Sys.which("clang"), Some(nothing))
            for (pool, option) in (("off", String[]), ("caller", ["--enzyme-option=-enzyme-pool-allocations=caller"]))
                export_dir = joinpath(dir, "export-$pool")
                run(pipeline(`$python $(joinpath(pkgdir(ReactiveKernels), "benchmark", "cpp_export", "export.py")) $unit $export_dir
                    --clang $clang --opt $opt --enzyme $plugin $option --cbe $cbe`;
                    stdout = joinpath(dir, "export-$pool.log"), stderr = joinpath(dir, "export-$pool.err")))
                kernel = joinpath(export_dir, "kernel.c")
                objects = Dict{String,String}()
                for (name, compiler) in (("gcc", gcc), ("clang", cc))
                    compiler === nothing && continue
                    objects[name] = joinpath(dir, "kernel-$pool-$name.o")
                    run(`$compiler -std=gnu17 -O2 -fPIC -c $kernel -o $(objects[name])`)
                end
                @test haskey(objects, "gcc") && haskey(objects, "clang")
                for (name, o) in objects
                    undefined = Set(split(read(`nm -u --format=just-symbols $o`, String)))
                    @test setdiff(undefined, EXPORTED_C_SYMBOLS) == Set()
                    pool == "caller" && @test any(l -> occursin(r"\sW\s+__enzyme_pool_create$", l), readlines(`nm $o`))
                end
                exported = joinpath(dir, "exported-$pool." * Libdl.dlext)
                run(`$gcc -shared -fPIC $(objects["gcc"]) $counter $WRAP -o $exported`)
                push!(libraries, "exported $pool" => exported)
            end
        end
        references = Dict{String,Any}()
        @testset "$kind" for (kind, lib) in libraries
            handle = Libdl.dlopen(lib)
            try
                g, g_ws = Libdl.dlsym(handle, :wsg_gradient), Libdl.dlsym(handle, :wsg_gradient_ws)
                w = ccall(Libdl.dlsym(handle, :wsg_workspace_new), Ptr{Cvoid}, ())
                function gradient(w, q, s)
                    v, dq, ds = Ref(NaN), fill(NaN, length(q)), Ref(NaN)
                    status = w === nothing ?
                        ccall(g, Cint, (Ptr{Float64}, Int64, Float64, Ref{Float64}, Ptr{Float64}, Ref{Float64}), q, length(q), s, v, dq, ds) :
                        ccall(g_ws, Cint, (Ptr{Cvoid}, Ptr{Float64}, Int64, Float64, Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                              w, q, length(q), s, v, dq, ds)
                    (status, v[], dq, ds[])
                end
                # The same value and derivatives, bit for bit, with and without a
                # workspace, and against a finite difference of the value.
                for n in SIZES
                    q = points(n)
                    reference = gradient(nothing, q, 1.25)
                    @test reference[1] == 0
                    @test same_bits(gradient(w, q, 1.25), reference) && same_bits(gradient(C_NULL, q, 1.25), reference)
                    n == 0 && continue
                    h = 1e-6
                    f(s) = gradient(nothing, q, s)[2]
                    @test reference[4] ≈ (f(1.25 + h) - f(1.25 - h)) / 2h rtol = 1e-6
                end
                q = points(50)
                plain = counted(() -> foreach(_ -> gradient(nothing, q, 1.25), 1:10), handle)
                reused = counted(() -> foreach(_ -> gradient(w, q, 1.25), 1:10), handle)
                @test reused[1] == reused[2]
                @test plain[1] == plain[2]
                @test reused[1] < plain[1]
                # With Enzyme's pool, nothing at all.
                endswith(kind, "off") || @test reused == (0, 0)
                references[kind] = Any[gradient(w, q, 1.25)]
                ccall(Libdl.dlsym(handle, :wsg_workspace_free), Cvoid, (Ptr{Cvoid},), w)
                # The record entry's gradient, against the closed form.
                rg, rg_ws = Libdl.dlsym(handle, :wsrg_gradient), Libdl.dlsym(handle, :wsrg_gradient_ws)
                wr = ccall(Libdl.dlsym(handle, :wsrg_workspace_new), Ptr{Cvoid}, ())
                B = [0.5 -1.0 2.0; 1.5 0.25 -0.5; -2.0 1.0 0.75; 0.1 0.2 0.3]
                q3, s = [0.3, -1.2, 0.8], 1.5
                function record_gradient_call(w)
                    inputs = Ref(WsRecordInputs(WsVector(pointer(q3), 3), WsMatrix(pointer(B), size(B)...), s))
                    v, dq, ds = Ref(NaN), fill(NaN, 3), Ref(NaN)
                    status = GC.@preserve q3 B (w === nothing ?
                        ccall(rg, Cint, (Ref{WsRecordInputs}, Ref{Float64}, Ptr{Float64}, Ref{Float64}), inputs, v, dq, ds) :
                        ccall(rg_ws, Cint, (Ptr{Cvoid}, Ref{WsRecordInputs}, Ref{Float64}, Ptr{Float64}, Ref{Float64}),
                              w, inputs, v, dq, ds))
                    (status, v[], dq, ds[])
                end
                reference = record_gradient_call(nothing)
                @test reference[1] == 0
                @test reference[2] ≈ -0.75 * sum(abs2, B * q3) rtol = 1e-14
                @test reference[3] ≈ -s .* (B' * (B * q3)) rtol = 1e-13
                @test reference[4] ≈ -0.5 * sum(abs2, B * q3) rtol = 1e-14
                @test same_bits(record_gradient_call(wr), reference) && same_bits(record_gradient_call(C_NULL), reference)
                plain = counted(() -> foreach(_ -> record_gradient_call(nothing), 1:10), handle)
                reused = counted(() -> foreach(_ -> record_gradient_call(wr), 1:10), handle)
                @test reused[1] == reused[2]
                @test plain[1] == plain[2]
                @test reused[1] < plain[1]
                endswith(kind, "off") || @test reused == (0, 0)
                push!(references[kind], record_gradient_call(wr))
                ccall(Libdl.dlsym(handle, :wsrg_workspace_free), Cvoid, (Ptr{Cvoid},), wr)
            finally
                Libdl.dlclose(handle)
            end
        end
        # Every pool gives the values and derivatives of the same pipeline
        # without one, bit for bit: an IR build those of `off`, the exported C
        # those of `exported off` (export.py's own clang flags change the IR
        # Enzyme differentiates, and with it the order adjoints are summed in).
        for (kind, r) in references
            @test all(map(same_bits, r, references[startswith(kind, "exported") ? "exported off" : "off"]))
        end
    end
end
end
