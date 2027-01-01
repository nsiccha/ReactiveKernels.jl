module CppNestedGathersTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl, Enzyme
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

# One level more: groups of rows put in the order of `idx`, then joined twice, over
# the groups and over their rows. A row and a group may be empty.
const Groups = Vector{Vector{Vector{Float64}}}
@kernel join_groups(xs::Groups, idx::Vector{Int64}) = rows = reduce(vcat, xs[idx])
@kernel flatten_groups(xs::Groups, idx::Vector{Int64}) = begin
    picked = xs[idx]
    rows = reduce(vcat, picked)
    z = reduce(vcat, rows)
end
# The same with groups the body makes.
@kernel flatten_made(q::Vector{Float64}, c::Vector{Int64}, idx::Vector{Int64}) = begin
    groups = [[q[1:n] .* m for n in c] for m in 1:3]
    picked = groups[idx]
    rows = reduce(vcat, picked)
    z = reduce(vcat, rows)
    total = sum(z[i] * i for i in eachindex(z))
end
# A read-only gather of groups, and elements that are matrices and named tuples
# which hold a vector, gathered and joined.
@kernel viewed_groups(q::Vector{Float64}, c::Vector{Int64}, idx::Vector{Int64}) = total = begin
    groups = [[q[1:n] .* m for n in c] for m in 1:3]
    v = view(groups, idx)
    t = 0.0
    for i in eachindex(v), j in eachindex(v[i]), k in eachindex(v[i][j])
        t += v[i][j][k] * (i + 10j)
    end
    t
end
@kernel matrix_elements(q::Vector{Float64}, c::Vector{Int64}, idx::Vector{Int64}) = total = begin
    groups = [[q .* transpose(q[1:n]) .+ m for n in c] for m in 1:3]
    g = reduce(vcat, groups[idx])
    t = 0.0
    for i in eachindex(g), j in axes(g[i], 2), k in axes(g[i], 1)
        t += g[i][k, j] * (i + 10j + 100k)
    end
    t
end
@kernel record_elements(q::Vector{Float64}, c::Vector{Int64}, idx::Vector{Int64}) = total = begin
    groups = [[(row = q[1:n] .* m, scale = m + n) for n in c] for m in 1:3]
    g = reduce(vcat, groups[idx])
    h = g[[length(g), 1]]
    t = 0.0
    for x in (g, h), i in eachindex(x), k in eachindex(x[i].row)
        t += x[i].row[k] * x[i].scale * i
    end
    t
end
# A later write into a row reaches every array that holds it, as in Julia.
@kernel write_shared_row(q::Vector{Float64}, c::Vector{Int64}, idx::Vector{Int64}) = total = begin
    a = copy(q)
    groups = [[a, q], [q], [a]]
    g = reduce(vcat, groups[idx])
    a[1] = 7.0
    sum(g[i][1] * i for i in eachindex(g))
end
@kernel write_joined(q::Vector{Float64}, c::Vector{Int64}, idx::Vector{Int64}) = v = begin
    groups = [[zeros(2) for n in c] for m in 1:3]
    g = reduce(vcat, groups[idx])
    g[1][1] = 5.0
    groups[idx[1]][1][1]
end
@kernel write_gathered_group(q::Vector{Float64}, c::Vector{Int64}, idx::Vector{Int64}) = v = begin
    groups = [[zeros(2) for n in c] for m in 1:3]
    g = groups[idx]
    g[1][1][1] = 5.0
    groups[idx[1]][1][1]
end
@kernel gather_written_rows(q::Vector{Float64}, c::Vector{Int64}, idx::Vector{Int64}) = v = begin
    rows = [zeros(2) for n in c]
    rows[1][1] = 5.0
    reduce(vcat, [rows[idx], rows[idx]])[1][1]
end
@kernel gather_strings(names::Vector{String}, idx::Vector{Int64}) = n = length(names[idx])

struct Span{T}
    data::Ptr{T}
    length::Int64
end
span(a::Vector) = Span(pointer(a), length(a))
struct GatherInputs{I}
    ys::Span{Span{Float64}}
    idx::Span{I}
end
struct GroupInputs
    xs::Span{Span{Span{Float64}}}
    idx::Span{Int64}
end
struct VectorOutput
    data::Ptr{Float64}
    capacity::Int64
    length::Int64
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

const MADE = (:flatten_made, :viewed_groups, :matrix_elements, :record_elements, :write_shared_row)
const MADE_CALLS = (([2, 0, 3], [3, 1, 3]), ([1, 3], [2]), ([0], [1, 2]), ([3, 1], [3, 2, 1]))

@testset "C++ gathers and joins of deeper nested vectors" begin
    for name in (:write_joined, :write_gathered_group)
        kernel = getfield(@__MODULE__, name)
        @test prepare(kernel; want=:v)([1.0], [2, 1], [1]) == 5.0
        @test_throws CppEmissionError cpp_source(kernel; want=:v, runtime=:portable)
    end
    @test prepare(gather_written_rows; want=:v)([1.0], [2, 1], [1]) == 5.0
    # Both gathers hold the written row, so the write into it is refused.
    @test_throws "which another name may hold" cpp_source(gather_written_rows; want=:v, runtime=:portable)
    @test_throws "reference-preserving portable storage" cpp_source(flatten_made; want=:total, runtime=:exceptions)
    @test_throws "of a vector of numbers, or of vectors, matrices, tuples" cpp_source(
        gather_strings; want=:n, runtime=:portable)
    joined = cpp_entry(join_groups; want=:rows, name=:join_groups)
    flat = cpp_entry(flatten_groups; want=:z, name=:flatten_groups)
    made = [cpp_source(getfield(@__MODULE__, name); want=:total, name, runtime=:portable) for name in MADE]
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "compiled checks need a C++17 compiler"
        return
    end
    mktempdir() do dir
        file, library = joinpath(dir, "groups.cpp"), joinpath(dir, "groups." * Libdl.dlext)
        write(file, join((joined.source, flat.source, made...), "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -Wall -Werror $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            # `f(input)` with the descriptors of `xs` at every level alive.
            function with_groups(f, xs, idx)
                rows = [[span(row) for row in group] for group in xs]
                groups = [span(group) for group in rows]
                GC.@preserve xs idx rows groups f(Ref(GroupInputs(span(groups), span(idx))))
            end
            function call_flat(xs, idx)
                with_groups(xs, idx) do input
                    f = Libdl.dlsym(handle, :flatten_groups)
                    out = Ref(VectorOutput(C_NULL, 0, 0))
                    status = ccall(f, Cint, (Ref{GroupInputs}, Ref{VectorOutput}), input, out)
                    status == 0 || return status
                    z = Vector{Float64}(undef, out[].length)
                    out[] = VectorOutput(pointer(z), length(z), 0)
                    status = GC.@preserve z ccall(f, Cint, (Ref{GroupInputs}, Ref{VectorOutput}), input, out)
                    status == 0 ? z : status
                end
            end
            function call_joined(xs, idx)
                with_groups(xs, idx) do input
                    f = Libdl.dlsym(handle, :join_groups)
                    out = Ref(NestedOutputs(C_NULL, 0, 0, C_NULL, 0, 0))
                    status = ccall(f, Cint, (Ref{GroupInputs}, Ref{NestedOutputs}), input, out)
                    status == 0 || return status
                    table = Vector{Span{Float64}}(undef, out[].length)
                    values = Vector{Float64}(undef, out[].values_length)
                    out[] = NestedOutputs(pointer(table), length(table), 0, pointer(values), length(values), 0)
                    GC.@preserve table values begin
                        status = ccall(f, Cint, (Ref{GroupInputs}, Ref{NestedOutputs}), input, out)
                        status == 0 || return status
                        [copy(unsafe_wrap(Array, s.data, s.length)) for s in table]
                    end
                end
            end
            xs = [[[1.5, -2.0], Float64[], [3.25]], [[0.5]], Vector{Float64}[], [Float64[], [4.0, 5.0]]]
            native_rows, native_z = prepare(join_groups; want=:rows), prepare(flatten_groups; want=:z)
            for idx in ([1], [4, 1, 2], [2, 2, 3, 1], [1, 2, 3, 4])
                @test call_joined(xs, idx) == native_rows(xs, idx) == [row for i in idx for row in xs[i]]
                @test call_flat(xs, idx) == native_z(xs, idx) == [v for i in idx for row in xs[i] for v in row]
            end
            # A group without rows leaves rows to join and none to flatten.
            @test call_joined(xs, [3]) == native_rows(xs, [3]) == Vector{Float64}[]
            @test_throws Exception native_z(xs, [3])
            @test call_flat(xs, [3]) == 10
            # No groups is an error at the first join, as in Julia.
            @test_throws Exception native_rows(xs, Int64[])
            @test call_joined(xs, Int64[]) == 10
            @test_throws BoundsError native_rows(xs, [1, 5])
            @test call_joined(xs, [1, 5]) == call_flat(xs, [0]) == 3
            q = [0.5, -1.25, 2.0]
            for name in MADE, (c, idx) in MADE_CALLS
                native = prepare(getfield(@__MODULE__, name); want=:total)
                expected = try
                    native(q, c, idx)
                catch
                    nothing
                end
                value, before = Ref(NaN), copy(q)
                status = ccall(Libdl.dlsym(handle, name), Cint,
                    (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ref{Float64}),
                    q, length(q), c, length(c), idx, length(idx), value)
                @test expected === nothing ? status != 0 : status == 0 && value[] == expected
                @test q == before
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "Ordinary native and static Enzyme through nested gathers" begin
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    source = join((cpp_source(kernel; want=:total, name, runtime=:portable, gradient=:q)
                   for (name, kernel) in (:gather_total => gather_total, :flatten_made => flatten_made)), "\n")
    mktempdir() do dir
        handle = Libdl.dlopen(cpp_library(source; dir))
        try
            calls = (([2, 0, 3], [3, 1, 3]), ([1, 3], [2, 2, 1]))
            for (name, kernel, cases) in ((:gather_total_gradient, gather_total, ((Int64[], Int64[]), calls...)),
                                          (:flatten_made_gradient, flatten_made, calls)), (c, idx) in cases
                native = prepare(kernel; want=:total)
                fg = Libdl.dlsym(handle, name)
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
