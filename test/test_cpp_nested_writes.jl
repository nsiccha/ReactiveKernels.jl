module CppNestedWritesTests

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source, CppEmissionError

# A row partition: one pass counts each cell's rows, a second fills every
# cell in place (`rows[a][j] = r`). Labels outside 1:n belong to no cell.
@traceable function partition_rows(labels, n)
    counts = zeros(Int64, n)
    for r in eachindex(labels)
        a = labels[r]
        if 1 <= a <= n
            counts[a] += 1
        end
    end
    rows = [Vector{Int64}(undef, counts[k]) for k in 1:n]
    for k in 1:n
        counts[k] = 0
    end
    for r in eachindex(labels)
        a = labels[r]
        if 1 <= a <= n
            counts[a] += 1
            rows[a][counts[a]] = r
        end
    end
    rows
end
@kernel partition(labels::Vector{Int64}, n::Int64) = rows = partition_rows(labels, n)
# A label the second pass reads out of bounds: Julia's BoundsError, status 3.
@kernel partition_unchecked(labels::Vector{Int64}, n::Int64) = rows = begin
    rows = [zeros(Int64, n) for k in 1:2]
    for r in eachindex(labels)
        rows[1][labels[r]] = r
    end
    rows
end

# Each write form into an element: an entry and its update, a slice of
# entries, a broadcast into a slice and into the whole element. Headers of
# the elements and of the vector are read between the writes.
@kernel element_writes(q::Vector{Float64}, c::Vector{Int64}, m::Int64) = total = begin
    rows = [zeros(c[k]) for k in eachindex(c)]
    for k in eachindex(c)
        for j in 1:length(rows[k])
            rows[k][j] = q[j] * k
            rows[k][j] += 1.0
        end
        if 1 <= m && m <= length(rows[k]) && m <= length(q)
            rows[k][1:m] = q[1:m]
            rows[k][1:m] .*= 2.0
        end
        rows[k] .+= k
    end
    s = 0.0
    for k in eachindex(rows)
        for j in eachindex(rows[k])
            s += j * k * rows[k][j]
        end
    end
    s
end

# Julia keeps each of these aliases, and a write into an element would reach
# another name the translation may hold as a copy, or caller storage: each
# raises `CppEmissionError` (todo `0t0jiyu`, "A write that could reach an
# input, or an alias kept elsewhere, still raises").
@traceable function write_input_row(rows)
    rows[1][1] = 5
    rows[1][1]
end
@kernel input_row(rows::Vector{Vector{Int64}}) = v = write_input_row(rows)
@kernel input_rows(rows::Vector{Vector{Int64}}) = v = begin
    copied = [r for r in rows]
    copied[1][1] = 5
    rows[1][1]
end
@kernel named_element(n::Int64) = v = begin
    y = zeros(Int64, 2)
    rows = [k == 1 ? y : zeros(Int64, 2) for k in 1:n]
    rows[1][1] = 5
    y[1]
end
# `push!` onto a nested vector is not translated at all yet; once it is, the
# whole read of `rows` before the write keeps this refused.
@kernel pushed_alias(n::Int64) = v = begin
    rows = [zeros(Int64, 1) for k in 1:n]
    y = zeros(Int64, 2)
    push!(rows, y)
    rows[end][1] = 5
    y[1]
end
@kernel element_alias(n::Int64) = v = begin
    rows = [zeros(2) for k in 1:n]
    row = rows[1]
    rows[1][1] = 5.0
    row[1]
end
@kernel copied_before(n::Int64) = v = begin
    rows = [zeros(2) for k in 1:n]
    kept = copy(rows)
    rows[1][1] = 5.0
    kept[1][1]
end
@kernel shared_element(n::Int64) = v = begin
    y = zeros(2)
    rows = [y for k in 1:n]
    rows[1][1] = 5.0
    rows[2][1]
end
@kernel sliced_rows(n::Int64) = v = begin
    rows = [zeros(2) for k in 1:n]
    rows[1][1] = 5.0
    rows[1:1][1][1]
end

struct Span{T}
    data::Ptr{T}
    length::Int64
end
struct PartitionInputs
    labels::Span{Int64}
    n::Int64
end
# `partition_outputs`: the rows' descriptors, then the packed values.
struct PartitionOutputs
    data::Ptr{Span{Int64}}
    capacity::Int64
    length::Int64
    values::Ptr{Int64}
    values_capacity::Int64
    values_length::Int64
end

@testset "C++ writes into elements a nested vector alone holds" begin
    entry = cpp_entry(partition; want=:rows, name=:partition)
    unchecked = cpp_entry(partition_unchecked; want=:rows, name=:partition_unchecked)
    writes = cpp_source(element_writes; want=:total, name=:element_writes, runtime=:portable)
    # One store through one element handle, inside the runtime loop over the
    # labels; the source is the same for every input size.
    @test count("rk_cpp::writable(", entry.source) == 1
    @test occursin(r"for \(const int64_t rk_r\w* : ", entry.source)
    # The exception runtime has no nested arrays (`test_cpp_nested_arrays.jl`).
    @test_throws CppEmissionError cpp_source(partition; want=:rows, runtime=:exceptions)
    shared = "which another name may hold"
    for (k, args, native, reason) in ((input_rows, ([[1, 2], [3]],), 5, shared),
                                      (named_element, (2,), 5, shared),
                                      (pushed_alias, (2,), 5, "`push!` onto a Vector{Vector{Int64}}"),
                                      (element_alias, (2,), 5.0, shared), (copied_before, (2,), 5.0, shared),
                                      (shared_element, (2,), 5.0, shared),
                                      (sliced_rows, (2,), 5.0, "which only one name may hold"))
        @test prepare(k; want=:v)(deepcopy.(args)...) == native
        error = try
            cpp_source(k; want=:v, runtime=:portable)
            nothing
        catch e
            e
        end
        @test error isa CppEmissionError && occursin(reason, sprint(showerror, error))
    end
    # A write into an input's row stays a write into a borrowed input.
    @test_throws "writing a borrowed input" cpp_source(input_row; want=:v, runtime=:portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "compiled checks need a C++17 compiler"
        return
    end
    mktempdir() do dir
        file, library = joinpath(dir, "writes.cpp"), joinpath(dir, "writes." * Libdl.dlext)
        write(file, join((entry.source, unchecked.source, writes), "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -Wall -Werror $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            function call(name, labels, n)
                input = Ref(PartitionInputs(Span(pointer(labels), length(labels)), n))
                query = Ref(PartitionOutputs(C_NULL, 0, 0, C_NULL, 0, 0))
                f = Libdl.dlsym(handle, name)
                status = GC.@preserve labels ccall(f, Cint, (Ref{PartitionInputs}, Ref{PartitionOutputs}), input, query)
                status == 0 || return status
                table = Vector{Span{Int64}}(undef, query[].length)
                values = Vector{Int64}(undef, query[].values_length)
                out = Ref(PartitionOutputs(pointer(table), length(table), 0, pointer(values), length(values), 0))
                status = GC.@preserve labels table values ccall(f, Cint,
                    (Ref{PartitionInputs}, Ref{PartitionOutputs}), input, out)
                status == 0 || return status
                GC.@preserve table values [copy(unsafe_wrap(Array, s.data, s.length)) for s in table]
            end
            native = prepare(partition; want=:rows)
            for (labels, n) in ((Int64[], 0), (Int64[], 3), ([1, 2, 1, 3, 2], 3), ([2, 2, 2], 3),
                                ([0, 4, 1, -1, 1], 3), (rand(1:7, 1000), 7))
                expected = native(labels, n)
                @test expected == [findall(==(k), labels) for k in 1:n]
                @test call(:partition, labels, n) == expected
            end
            @test call(:partition_unchecked, [1, 2], 2) == prepare(partition_unchecked; want=:rows)([1, 2], 2)
            @test_throws BoundsError prepare(partition_unchecked; want=:rows)([1, 3], 2)
            @test call(:partition_unchecked, [1, 3], 2) == 3
            native_writes = prepare(element_writes; want=:total)
            f = Libdl.dlsym(handle, :element_writes)
            out = Ref(NaN)
            for (q, c, m) in (([0.5, -1.25, 2.0], Int64[], 1), ([0.5, -1.25, 2.0], [0, 3, 1, 2], 2),
                              ([0.5, -1.25, 2.0], [3, 3], 0), ([0.5, -1.25, 2.0], [2, 1], 3))
                @test ccall(f, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Int64, Ref{Float64}),
                            q, length(q), c, length(c), m, out) == 0
                @test out[] == native_writes(q, c, m)
            end
            @test_throws BoundsError native_writes([0.5], [2], 1)
            @test ccall(f, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Int64, Ref{Float64}),
                        [0.5], 1, [2], 1, 1, out) == 3
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "Ordinary native and static Enzyme through element writes" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang, opt = Sys.which("clang++-21"), Sys.which("opt-21")
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    source = cpp_source(element_writes; want=:total, name=:element_writes, runtime=:portable, gradient=:q)
    mktempdir() do dir
        file, ll, ell, bc, library = (joinpath(dir, "writes" * ext) for ext in
            (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            native = prepare(element_writes; want=:total)
            fg = Libdl.dlsym(handle, :element_writes_gradient)
            for (c, m) in ((Int64[], 1), ([0, 3, 1, 2], 2), ([3, 3], 0), ([2, 1], 3))
                q = [0.5, -1.25, 2.0]
                native_dq = zero(q)
                Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                    Enzyme.Duplicated(q, native_dq), Enzyme.Const(c), Enzyme.Const(m))
                before, value, dq = copy(q), Ref(NaN), fill(NaN, length(q))
                @test ccall(fg, Cint, (Ptr{Float64}, Int64, Ptr{Int64}, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                    q, length(q), c, length(c), m, value, dq) == 0
                @test value[] == native(q, c, m)
                @test dq ≈ native_dq atol=1e-12
                @test q == before
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end # module
