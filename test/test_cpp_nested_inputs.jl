module CppNestedInputsTests
using ReactiveKernels, Test, Libdl
using CategoricalArrays: levels

@kernel nested_score(q::Vector{Float64}, rows::Vector{Vector{Int64}}, enabled::Bool) = begin
    score = begin
        s = 0.0
        if enabled
            for i in 1:length(rows)
                row = rows[i]
                for j in 1:length(row)
                    s += q[row[j]] ^ 2
                end
            end
        end
        s
    end
end
@kernel group_count(g::Vector{String}) = n = length(sort(unique(g)))
@kernel level_count(g::Vector{String}) = n = length(levels(g))

# The result exposes the order of both arrays without exporting strings:
# the first position of each distinct label in the full sorted array,
# followed by the exact matches of queries in the sorted distinct levels.
@kernel label_codes(g::Vector{String}, queries::Vector{String}) = codes = begin
    seen = unique(g)
    ordered = sort(g)
    levels = sort(seen)
    result = zeros(Int64, length(seen) + length(queries))
    for i in eachindex(seen)
        result[i] = searchsortedfirst(ordered, seen[i])
    end
    for i in eachindex(queries)
        k = searchsortedfirst(levels, queries[i])
        if k <= length(levels) && isequal(levels[k], queries[i])
            result[length(seen) + i] = k
        end
    end
    result
end
@kernel label_literal(g::Vector{String}) = hit = !isempty(g) && g[1] == "a\0b"
@kernel label_template(g::Vector{String}, n::Int64) = hit = !isempty(g) && g[1] == "id-$n"
@kernel label_message(g::Vector{String}) = n = begin
    isempty(g) || error("unexpected $(g[1])")
    length(g)
end
@kernel nested_cube(blocks::Vector{Vector{Vector{Float64}}}) = begin
    score = begin
        s = 0.0
        for i in 1:length(blocks)
            block = blocks[i]
            for j in 1:length(block)
                row = block[j]
                for k in 1:length(row)
                    s += row[k]
                end
            end
        end
        s
    end
end
@kernel nested_records(records::Vector{Tuple{Float64,Matrix{Float64}}}) = begin
    score = begin
        s = 0.0
        for i in 1:length(records)
            r = records[i]
            a = r[2]
            for j in 1:length(a)
                s += r[1] * a[j]
            end
        end
        s
    end
end
@kernel nested_matrix(blocks::Matrix{Vector{Float64}}) = begin
    score = begin
        s = 0.0
        for i in 1:length(blocks)
            block = blocks[i]
            for j in 1:length(block)
                s += block[j]
            end
        end
        s
    end
end
@kernel range_score(q::Vector{Float64}, values, enabled::Bool) = begin
    score = begin
        s = 0.0
        if enabled
            for i in 1:length(values)
                s += q[1] * values[i] * values[i]
            end
        end
        s
    end
end

# C descriptor storage, kept alive independently of Julia's pointer-rich arrays.
struct VectorRecord{T}
    data::Ptr{T}
    length::Int64
end
struct MatrixRecord{T}
    data::Ptr{T}
    rows::Int64
    cols::Int64
end
struct ScoreInputs
    q::VectorRecord{Float64}
    rows::VectorRecord{VectorRecord{Int64}}
    enabled::Bool
end
record(a::Vector{T}) where {T} = VectorRecord(pointer(a), length(a))
record(a::Matrix{T}) where {T} = MatrixRecord(pointer(a), size(a)...)

function compile_source(dir, source, name; plugin = "")
    file = joinpath(dir, name * ".cpp")
    library = joinpath(dir, name * "." * Libdl.dlext)
    write(file, source)
    if isempty(plugin)
        run(`$(Sys.which("c++")) -std=c++17 -O1 -fno-exceptions -fPIC -shared -Wall -Werror $file -o $library`)
    else
        clang = get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21")
        opt = get(ENV, "RK_CPP_ENZYME_OPT", "opt-21")
        ll, ell = joinpath(dir, name * ".ll"), joinpath(dir, name * ".e.ll")
        run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$clang -O2 -fPIC -shared $ell -o $library`)
    end
    Libdl.dlopen(library)
end

const Labels = VectorRecord{VectorRecord{UInt8}}
label_bytes(g) = [collect(codeunits(x)) for x in g]

@testset "Portable string descriptors and ordering" begin
    entry = cpp_entry(group_count; have=(:g,), want=:n, name=:group_count)
    counted = cpp_entry(level_count; want=:n, name=:level_count)
    codes = cpp_entry(label_codes; want=:codes, name=:label_codes)
    literal = cpp_entry(label_literal; want=:hit, name=:label_literal)
    message = cpp_entry(label_message; want=:n, name=:label_message)
    # The portable backend keeps only a template for an exception. Comparing
    # its text to the input would look up the literal dollar sign and name.
    @test prepare(label_template)(["id-1"], 1)
    @test_throws CppEmissionError cpp_entry(label_template; want=:hit, name=:label_template)
    @test occursin("const uint8_t* data;", cpp_header(entry))
    @test occursin("for (int64_t rk_input_index", entry.source)
    @test occursin("rk_cpp::order_indices<true>", entry.source)
    @test occursin("rk_cpp::order_indices<false>", entry.source)
    @test occursin("rk_cpp::search_first(", codes.source)
    labels = ["z", "", "a\0b", "é", "a", "e\u0301", "α", "a\0", "é", "😀", "a", ""]
    queries = ["", "a", "a\0", "a\0b", "b", "é", "e\u0301", "α", "😀", "\U0010ffff"]
    cases = (["z", "a", "z"], ["z", "a", "b"], String[], [""], ["a\0b"], labels, repeat(labels, 100))
    native = prepare(label_codes)
    if Sys.which("c++") === nothing
        @test_skip "compiled string checks need a C++17 compiler"
    else
        mktempdir() do dir
            src = join((entry.source, counted.source, codes.source, literal.source, message.source), "\n")
            lib = compile_source(dir, src, "labels")
            try
                groups = Libdl.dlsym(lib, :group_count)
                count_levels = Libdl.dlsym(lib, :level_count)
                encode = Libdl.dlsym(lib, :label_codes)
                hit = Libdl.dlsym(lib, :label_literal)
                guard = Libdl.dlsym(lib, :label_message)
                for g in cases
                    # Equal strings at different addresses, including prefixes and embedded NULs.
                    a, b = label_bytes(g), label_bytes(queries)
                    rows, keys = record.(a), record.(b)
                    out, nlevels, matches = Ref(Int64(-1)), Ref(Int64(-1)), Ref(false)
                    data = fill(Int64(-1), length(g) + length(queries))
                    result = Ref((pointer(data), Int64(length(data)), Int64(-1)))
                    GC.@preserve a b rows keys data begin
                        @test ccall(guard, Cint, (Ref{Labels}, Ref{Int64}), record(rows), out) == (isempty(g) ? 0 : 10)
                        @test out[] == (isempty(g) ? 0 : -1)
                        @test ccall(groups, Cint, (Ref{Labels}, Ref{Int64}), record(rows), out) == 0
                        @test ccall(count_levels, Cint, (Ref{Labels}, Ref{Int64}), record(rows), nlevels) == 0
                        @test ccall(hit, Cint, (Ref{Labels}, Ref{Bool}), record(rows), matches) == 0
                        @test ccall(encode, Cint, (Ref{Tuple{Labels,Labels}}, Ref{Tuple{Ptr{Int64},Int64,Int64}}),
                            (record(rows), record(keys)), result) == 0
                    end
                    @test out[] == length(unique(g))
                    @test nlevels[] == length(levels(g))
                    @test matches[] == (!isempty(g) && first(g) == "a\0b")
                    @test data[1:result[][3]] == native(g, queries)
                    @test (a, b) == (label_bytes(g), label_bytes(queries))
                    @test (rows, keys) == (record.(a), record.(b))
                end
                bytes = collect(codeunits("abcdefgh"))
                empty_label = VectorRecord(Ptr{UInt8}(0), Int64(0))
                rows = [record(bytes), empty_label, record(bytes)]
                GC.@preserve bytes rows begin
                    out = Ref(Int64(-1))
                    @test ccall(groups, Cint, (Ref{Labels}, Ref{Int64}), record(rows), out) == 0
                    @test out[] == 2
                    for address in (pointer(bytes), pointer(rows))
                        @test ccall(groups, Cint, (Ref{Labels}, Ptr{Int64}), record(rows), Ptr{Int64}(address)) == 1
                    end
                    @test bytes == codeunits("abcdefgh")
                    @test rows == [record(bytes), empty_label, record(bytes)]
                    for bad in (VectorRecord(Ptr{UInt8}(0), Int64(1)), VectorRecord(pointer(bytes), Int64(-1)))
                        rows[end] = bad
                        @test ccall(groups, Cint, (Ref{Labels}, Ref{Int64}), record(rows), out) == 1
                        @test out[] == 2
                    end
                    for bad in (Labels(C_NULL, 1), Labels(pointer(rows), -1), Labels(pointer(rows), typemax(Int64)))
                        @test ccall(groups, Cint, (Ref{Labels}, Ref{Int64}), bad, out) == 1
                        @test out[] == 2
                    end
                end
            finally
                Libdl.dlclose(lib)
            end
        end
    end
end

@testset "Recursive numerical C++ input descriptors" begin
    entry = cpp_entry(nested_score; have=(:q, :rows, :enabled), want=:score, name=:nested_score)
    cube = cpp_entry(nested_cube; want=:score, name=:nested_cube)
    records = cpp_entry(nested_records; want=:score, name=:nested_records)
    matrix = cpp_entry(nested_matrix; want=:score, name=:nested_matrix)
    @test occursin("nested_score_inputs_rk_rows_element* data", cpp_header(entry.source))
    # Extents change neither the layout nor any emitted loop body.
    for n in (0, 1, 23, 200)
        rows = [collect(1:i) for i in 1:n]
        @test cpp_source(nested_score; have=(:q, :rows, :enabled), want=:score,
            name=:nested_score, runtime=:portable, types=(Vector{Float64}, typeof(rows), Bool)) == entry.source
    end
    @test occursin("VECTOR_ELT", cpp_r_bindings(entry))
    @test occursin("stride: 16", cpp_wasm_bindings(entry).js)
    if Sys.which("node") !== nothing
        mktempdir() do dir
            write(joinpath(dir, "nested.mjs"), cpp_wasm_bindings(entry).js)
            cp(joinpath(@__DIR__, "fixtures", "cpp_nested_bindings.mjs"), joinpath(dir, "check.mjs"))
            @test occursin("nested binding checks passed", read(`$(Sys.which("node")) $dir/check.mjs`, String))
        end
    end
    if Sys.which("c++") === nothing
        @test_skip "compiled nested-input checks need a C++17 compiler"
    else
        mktempdir() do dir
            if Sys.which("R") !== nothing && Sys.which("Rscript") !== nothing
                rsource = joinpath(dir, "nested_r.cpp")
                rbindings = joinpath(dir, "nested_bindings.c")
                write(rsource, entry.source * "\n" * cube.source)
                write(rbindings, cpp_r_bindings([entry, cube]))
                run(addenv(`$(Sys.which("R")) CMD SHLIB $rsource $rbindings`, "PKG_CXXFLAGS" => "-std=c++17"))
                rcheck = joinpath(@__DIR__, "fixtures", "cpp_nested_bindings.R")
                @test occursin("nested binding checks passed",
                    read(`$(Sys.which("Rscript")) --vanilla $rcheck $(joinpath(dir, "nested_r." * Libdl.dlext))`, String))
            end
            handle = compile_source(dir, join((entry.source, cube.source, records.source, matrix.source), "\n"), "nested")
            try
                call = Libdl.dlsym(handle, :nested_score)
                native = prepare(nested_score; have=(:q, :rows, :enabled), want=:score)
                q = [0.2, -0.5, 1.1]
                for rows in (Vector{Int64}[], [Int64[]], [[1], Int64[], [3, 1, 2]], [Int64[1, 3] for _ in 1:257]), enabled in (false, true)
                    descriptors = record.(rows)
                    input = Ref(ScoreInputs(record(q), record(descriptors), enabled))
                    output = Ref(-999.0)
                    saved = deepcopy(rows)
                    GC.@preserve q rows descriptors begin
                        @test ccall(call, Cint, (Ref{ScoreInputs}, Ref{Float64}), input, output) == 0
                    end
                    @test output[] ≈ native(q, rows, enabled)
                    @test rows == saved
                end
                row = Int64[4]
                descriptors = [record(row)]
                GC.@preserve q row descriptors begin
                    output = Ref(-999.0)
                    @test ccall(call, Cint, (Ref{ScoreInputs}, Ref{Float64}),
                        Ref(ScoreInputs(record(q), record(descriptors), false)), output) == 0
                    @test output[] == 0
                    @test ccall(call, Cint, (Ref{ScoreInputs}, Ref{Float64}),
                        Ref(ScoreInputs(record(q), record(descriptors), true)), output) == 3
                    @test output[] == 0
                    for bad in (VectorRecord(Ptr{Int64}(0), Int64(1)), VectorRecord(pointer(row), Int64(-1)),
                            VectorRecord(pointer(row), typemax(Int64)))
                        descriptors[1] = bad
                        @test ccall(call, Cint, (Ref{ScoreInputs}, Ref{Float64}),
                            Ref(ScoreInputs(record(q), record(descriptors), true)), output) == 1
                        @test output[] == 0
                    end
                end
                # The output record must not alias an inner numerical buffer
                # or a descriptor buffer; both are reachable input storage.
                row = Int64[1, 2]
                descriptors = [record(row)]
                GC.@preserve q row descriptors begin
                    input = Ref(ScoreInputs(record(q), record(descriptors), true))
                    @test ccall(call, Cint, (Ref{ScoreInputs}, Ptr{Float64}), input, Ptr{Float64}(pointer(row))) == 1
                    @test ccall(call, Cint, (Ref{ScoreInputs}, Ptr{Float64}), input, Ptr{Float64}(pointer(descriptors))) == 1
                    @test row == [1, 2]
                    @test descriptors == [record(row)]
                end
                a, b = [1.0, 3.0], Float64[]
                rows = [record(a), record(b)]
                blocks = [record(rows), record(rows)]
                values = [(2.0, record(reshape(a, 1, 2))), (-1.0, record(reshape(a, 2, 1)))]
                out = Ref(NaN)
                GC.@preserve a b rows blocks values begin
                    @test ccall(Libdl.dlsym(handle, :nested_cube), Cint,
                        (Ref{VectorRecord{VectorRecord{VectorRecord{Float64}}}}, Ref{Float64}), Ref(record(blocks)), out) == 0
                    @test out[] == 8.0
                    @test ccall(Libdl.dlsym(handle, :nested_records), Cint,
                        (Ref{VectorRecord{Tuple{Float64,MatrixRecord{Float64}}}}, Ref{Float64}), Ref(record(values)), out) == 0
                    @test out[] == 4.0
                    @test ccall(Libdl.dlsym(handle, :nested_matrix), Cint,
                        (Ref{MatrixRecord{VectorRecord{Float64}}}, Ref{Float64}), Ref(record(reshape(rows, 1, 2))), out) == 0
                    @test out[] == 4.0
                end
            finally
                Libdl.dlclose(handle)
            end

            plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
            if isempty(plugin)
                @test_skip "ordinary static reverse needs RK_CPP_ENZYME_PLUGIN"
            else
                gradient = cpp_entry(nested_score; have=(:q, :rows, :enabled), want=:score,
                    name=:nested_score, gradient=:q)
                handle = compile_source(dir, gradient.source, "nested_gradient"; plugin)
                try
                    call = Libdl.dlsym(handle, :nested_score_gradient)
                    for q in (Float64[], [0.2, -0.5, 1.1]), enabled in (false, true)
                        rows = isempty(q) ? [Int64[]] : [[1, 2], Int64[], [3, 1]]
                        descriptors = record.(rows)
                        input = Ref(ScoreInputs(record(q), record(descriptors), enabled))
                        out, grad = Ref(NaN), fill(NaN, length(q))
                        expected = zeros(length(q))
                        for row in rows, i in row
                            enabled && (expected[i] += 2q[i])
                        end
                        GC.@preserve q rows descriptors begin
                            @test ccall(call, Cint, (Ref{ScoreInputs}, Ref{Float64}, Ptr{Float64}), input, out, grad) == 0
                        end
                        @test out[] ≈ (enabled ? sum((sum(q[i]^2 for i in row; init=0.0) for row in rows); init=0.0) : 0.0)
                        @test grad ≈ expected
                    end
                    # Ordinary reverse must preserve the branch that skips
                    # the invalid gather, including an empty active input.
                    q, rows = Float64[], [Int64[100]]
                    descriptors = record.(rows)
                    input = Ref(ScoreInputs(record(q), record(descriptors), false))
                    out, grad = Ref(NaN), Float64[]
                    GC.@preserve q rows descriptors begin
                        @test ccall(call, Cint, (Ref{ScoreInputs}, Ref{Float64}, Ptr{Float64}), input, out, grad) == 0
                    end
                    @test out[] == 0.0
                    @test isempty(grad)
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "Numerical range values at the C++ boundary" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    if Sys.which("c++") === nothing
        @test_skip "compiled range-input checks need a C++17 compiler"
    else
        mktempdir() do dir
            for (j, ranges) in enumerate(((0.2 .* (1:n) ./ max(n, 1) for n in (0, 1, 25, 257)),
                    (range(-0.3, 0.7; length=n) for n in (0, 2, 25)),
                    (1:2:2n for n in (0, 1, 25)),
                    (LinRange(-0.3, 0.7, n) for n in (0, 2, 25))))
                first_source = nothing
                handle = nothing
                try
                    for values in ranges
                        entry = cpp_entry(range_score; have=(:q, :values, :enabled), want=:score,
                            name=:range_score, types=(Vector{Float64}, typeof(values), Bool),
                            gradient=isempty(plugin) ? () : :q)
                        if first_source === nothing
                            first_source = entry.source
                            handle = compile_source(dir, entry.source, "range_$j"; plugin)
                            @test occursin("rk_r_", cpp_r_bindings(entry))
                            @test occursin("dims: 1", cpp_wasm_bindings(entry).js)
                        else
                            @test entry.source == first_source
                        end
                        # Serialization writes logical array values; the
                        # original range still supplies the native reference.
                        storage = collect(values)
                        for enabled in (false, true)
                            q = enabled ? [1.7] : Float64[]
                            input = Ref((record(q), record(storage), enabled))
                            result = Ref(NaN)
                            native = prepare(range_score; have=(:q, :values, :enabled), want=:score)(q, values, enabled)
                            GC.@preserve q storage begin
                                @test ccall(Libdl.dlsym(handle, :range_score), Cint,
                                    (Ptr{Cvoid}, Ref{Float64}), input, result) == 0
                                @test result[] ≈ native
                                if !isempty(plugin)
                                    grad = zeros(length(q))
                                    @test ccall(Libdl.dlsym(handle, :range_score_gradient), Cint,
                                        (Ptr{Cvoid}, Ref{Float64}, Ptr{Float64}), input, result, grad) == 0
                                    @test result[] ≈ native
                                    @test grad ≈ (enabled ? [sum(abs2, values)] : Float64[])
                                end
                            end
                        end
                    end
                finally
                    handle === nothing || Libdl.dlclose(handle)
                end
            end
        end
    end
end

# A row of a nested input returned as an array result is borrowed caller
# storage. It is published from that row, written in place when the caller
# passes the row itself as the destination, and snapshotted only where an
# output buffer overlaps it (docs/src/cpp-aggregate.md).
@kernel nested_row(rows::Vector{Vector{Float64}}, k::Int64, x::Float64) = begin
    result = (rows[k], x)
end
struct RowInputs
    rows::VectorRecord{VectorRecord{Float64}}
    k::Int64
    x::Float64
end
mutable struct RowOutputs
    data::Ptr{Float64}
    capacity::Int64
    length::Int64
    item_2::Float64
end

@testset "Rows of nested inputs as array results" begin
    entry = cpp_entry(nested_row; want=:result, name=:nested_row)
    @test occursin("rk_cpp::abi_stage(rk_context", entry.source)
    if Sys.which("c++") === nothing
        @test_skip "compiled nested-row results need a C++17 compiler"
    else
        mktempdir() do dir
            handle = compile_source(dir, entry.source, "nested_row")
            try
                call = Libdl.dlsym(handle, :nested_row)
                native = prepare(nested_row; want=:result)
                call_row(rows, descriptors, k, outputs) = GC.@preserve rows descriptors ccall(call, Cint,
                    (Ref{RowInputs}, Ref{RowOutputs}), Ref(RowInputs(record(descriptors), k, 2.5)), outputs)
                rows = [[1.0, 2.0], [3.0, 4.0, 5.0], Float64[]]
                descriptors = record.(rows)
                saved = deepcopy(rows)
                for k in 1:3
                    destination = fill(-1.0, 3)
                    outputs = RowOutputs(pointer(destination), 3, -1, NaN)
                    GC.@preserve destination begin
                        @test call_row(rows, descriptors, k, outputs) == 0
                    end
                    expected = native(rows, k, 2.5)
                    @test outputs.length == length(expected[1]) && outputs.item_2 == expected[2]
                    @test destination[1:outputs.length] == expected[1]
                    @test all(==(-1.0), destination[(outputs.length + 1):end])
                    @test rows == saved
                end
                # The row itself as the destination already holds the result.
                outputs = RowOutputs(pointer(rows[2]), 3, -1, NaN)
                @test call_row(rows, descriptors, 2, outputs) == 0
                @test outputs.length == 3 && rows == saved
                # A destination overlapping the row at another offset receives
                # the row's values from a snapshot taken before any write.
                storage = [3.0, 4.0, 5.0, 6.0]
                shifted = [descriptors[1], VectorRecord(pointer(storage), Int64(3)), descriptors[3]]
                outputs = RowOutputs(pointer(storage) + sizeof(Float64), 3, -1, NaN)
                GC.@preserve storage begin
                    @test call_row(rows, shifted, 2, outputs) == 0
                end
                @test outputs.length == 3 && storage == [3.0, 3.0, 4.0, 5.0]
                # A bad row index publishes nothing.
                destination = fill(-1.0, 3)
                outputs = RowOutputs(pointer(destination), 3, -1, NaN)
                GC.@preserve destination begin
                    @test call_row(rows, descriptors, 4, outputs) == 3
                end
                @test outputs.length == -1 && isnan(outputs.item_2) && all(==(-1.0), destination)
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
end
