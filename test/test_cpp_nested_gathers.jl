module CppNestedGathersTests

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source, CppEmissionError

# Selected rows of a nested input, in the order of `idx`, repeats included
# (ReactiveKernelsPPL's per-cell selection of a ragged response, `y[idx]`).
@kernel gather_rows(ys::Vector{Vector{Float64}}, idx::Vector{Int64}) = g = ys[idx]
# The rows where a mask is true.
@kernel gather_masked(ys::Vector{Vector{Float64}}, keep::Vector{Bool}) = g = ys[keep]
# A read-only gather, `view(ys, idx)`, read entry by entry.
@kernel viewed_total(ys::Vector{Vector{Float64}}, idx::Vector{Int64}) = total = begin
    v = view(ys, idx)
    t = 0.0
    for i in eachindex(v)
        for j in eachindex(v[i])
            t += v[i][j] * i
        end
    end
    t
end
# Rows the body builds, gathered, then read entry by entry and by extent.
@kernel gather_total(q::Vector{Float64}, c::Vector{Int64}, idx::Vector{Int64}) = total = begin
    rows = [q[1:c[k]] .* k for k in eachindex(c)]
    g = rows[idx]
    t = 0.0
    for i in eachindex(g)
        for j in eachindex(g[i])
            t += g[i][j] * i
        end
    end
    t
end

# Julia's gather holds the same inner vectors, so a write into one of its
# elements reaches the vector it was gathered from (and the reverse). The
# translation keeps that alias, so it may not write through either.
@kernel write_gathered(c::Vector{Int64}, idx::Vector{Int64}) = v = begin
    rows = [zeros(c[k]) for k in eachindex(c)]
    g = rows[idx]
    g[1][1] = 5.0
    rows[idx[1]][1]
end
@kernel gather_written(n::Int64) = v = begin
    rows = [zeros(2) for k in 1:n]
    rows[1][1] = 5.0
    rows[[1, 1]][2][1]
end

struct Span{T}
    data::Ptr{T}
    length::Int64
end
span(a::Vector) = Span(pointer(a), length(a))
struct GatherInputs{I}
    ys::Span{Span{Float64}}
    idx::Span{I}
end
# A nested result: the rows' descriptors, then the packed values.
struct NestedOutputs
    data::Ptr{Span{Float64}}
    capacity::Int64
    length::Int64
    values::Ptr{Float64}
    values_capacity::Int64
    values_length::Int64
end

@testset "C++ gathers of vectors of vectors" begin
    # Julia's aliases, which the refusals below keep.
    @test prepare(write_gathered; want=:v)([2, 1], [1]) == 5.0
    @test prepare(gather_written; want=:v)(2) == 5.0
    @test_throws "which another name may hold" cpp_source(write_gathered; want=:v, runtime=:portable)
    @test_throws "which only one name may hold" cpp_source(gather_written; want=:v, runtime=:portable)
    # The exception runtime's `std::vector` elements would copy the rows: it
    # refuses a nested input at its ABI and a nested local where it is built.
    @test_throws "unsupported ABI type" cpp_source(gather_rows; want=:g, runtime=:exceptions)
    @test_throws "reference-preserving portable storage" cpp_source(gather_total; want=:total, runtime=:exceptions)
    rows = cpp_entry(gather_rows; want=:g, name=:gather_rows)
    masked = cpp_entry(gather_masked; want=:g, name=:gather_masked)
    viewed = cpp_entry(viewed_total; want=:total, name=:viewed_total)
    total = cpp_source(gather_total; want=:total, name=:gather_total, runtime=:portable)
    @test occursin(r"for \(int64_t", rows.source)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "compiled checks need a C++17 compiler"
        return
    end
    mktempdir() do dir
        file, library = joinpath(dir, "gathers.cpp"), joinpath(dir, "gathers." * Libdl.dlext)
        write(file, join((rows.source, masked.source, viewed.source, total), "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -Wall -Werror $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            function call(name, ys, index::Vector{I}) where {I}
                inner = [span(y) for y in ys]
                input = Ref(GatherInputs(span(inner), span(index)))
                f = Libdl.dlsym(handle, name)
                query = Ref(NestedOutputs(C_NULL, 0, 0, C_NULL, 0, 0))
                status = GC.@preserve ys inner index ccall(f, Cint,
                    (Ref{GatherInputs{I}}, Ref{NestedOutputs}), input, query)
                status == 0 || return status
                table = Vector{Span{Float64}}(undef, query[].length)
                values = Vector{Float64}(undef, query[].values_length)
                out = Ref(NestedOutputs(pointer(table), length(table), 0, pointer(values), length(values), 0))
                status = GC.@preserve ys inner index table values ccall(f, Cint,
                    (Ref{GatherInputs{I}}, Ref{NestedOutputs}), input, out)
                status == 0 || return status
                GC.@preserve table values [copy(unsafe_wrap(Array, s.data, s.length)) for s in table]
            end
            ys = [[1.5, -2.0], Float64[], [3.25], [0.5, 0.75, -1.0]]
            native = prepare(gather_rows; want=:g)
            for idx in (Int64[], [2], [4, 1, 4], [3, 3, 2, 1], [1, 2, 3, 4])
                @test call(:gather_rows, ys, idx) == native(ys, idx) == [ys[i] for i in idx]
            end
            @test call(:gather_rows, Vector{Float64}[], Int64[]) == Vector{Float64}[]
            @test_throws BoundsError native(ys, [5])
            @test call(:gather_rows, ys, [1, 5]) == 3
            @test call(:gather_rows, ys, [0]) == 3
            native_masked = prepare(gather_masked; want=:g)
            for keep in ([true, false, true, true], fill(false, 4))
                @test call(:gather_masked, ys, keep) == native_masked(ys, keep)
            end
            @test_throws BoundsError native_masked(ys, [true])
            @test call(:gather_masked, ys, [true]) == 3
            native_viewed = prepare(viewed_total; want=:total)
            fv, value = Libdl.dlsym(handle, :viewed_total), Ref(NaN)
            for idx in (Int64[], [4, 1, 4], [3, 3, 2, 1])
                inner = [span(y) for y in ys]
                input = Ref(GatherInputs(span(inner), span(idx)))
                @test GC.@preserve ys inner idx ccall(fv, Cint, (Ref{GatherInputs{Int64}}, Ref{Float64}),
                                                       input, value) == 0
                @test value[] == native_viewed(ys, idx)
            end
            native_total = prepare(gather_total; want=:total)
            f = Libdl.dlsym(handle, :gather_total)
            value = Ref(NaN)
            q = [0.5, -1.25, 2.0]
            for (c, idx) in ((Int64[], Int64[]), ([2, 0, 3], [3, 1, 3]), ([1, 3], [2, 2, 1]))
                @test ccall(f, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ref{Float64}),
                            q, length(q), c, length(c), idx, length(idx), value) == 0
                @test value[] == native_total(q, c, idx)
            end
            @test ccall(f, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ref{Float64}),
                        q, length(q), [1], 1, [2], 1, value) == 3
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "Ordinary native and static Enzyme through nested gathers" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang, opt = Sys.which("clang++-21"), Sys.which("opt-21")
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    source = cpp_source(gather_total; want=:total, name=:gather_total, runtime=:portable, gradient=:q)
    mktempdir() do dir
        file, ll, ell, bc, library = (joinpath(dir, "gathers" * ext) for ext in
            (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            native = prepare(gather_total; want=:total)
            fg = Libdl.dlsym(handle, :gather_total_gradient)
            for (c, idx) in ((Int64[], Int64[]), ([2, 0, 3], [3, 1, 3]), ([1, 3], [2, 2, 1]))
                q = [0.5, -1.25, 2.0]
                native_dq = zero(q)
                Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                    Enzyme.Duplicated(q, native_dq), Enzyme.Const(c), Enzyme.Const(idx))
                before, value, dq = copy(q), Ref(NaN), fill(NaN, length(q))
                @test ccall(fg, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64,
                                       Ref{Float64}, Ptr{Float64}),
                    q, length(q), c, length(c), idx, length(idx), value, dq) == 0
                @test value[] == native(q, c, idx)
                @test dq ≈ native_dq atol=1e-12
                @test q == before
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end # module
