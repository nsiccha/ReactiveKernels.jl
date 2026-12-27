module CppCategoricalLabelTests
# A categorical column reaches a C++ entry as its labels (todo `1hj9z82`): a
# column of numbers crosses the C ABI as a vector of numbers, one of text as
# `Vector{String}` does, and a label as its number. Its Julia type stays
# categorical, so an authored argument check passes, and the entry compares
# labels as Julia does. An order of labels, or a read of the pool, is refused,
# as `jax_source` refuses it. Each kernel is checked against native Julia in
# both C++ runtimes, through the C ABI, and through the WebAssembly and R
# bindings where their tools are present (R: R and Rscript; WebAssembly:
# RK_WASI_SYSROOT, clang-21, wasm-ld and Node).
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using CategoricalArrays: CategoricalValue, categorical, levels, levels!, levelcode, unwrap

const NumberLabel = CategoricalValue{Int64,UInt32}

# Columns of numbers; `level` is a number or a label of a column.
@kernel equal_count(theta::Float64, labels::AbstractVector{NumberLabel}, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        1.0 * (value == chosen)
    end
    result = theta * sum(column)
end
@kernel isequal_count(theta::Float64, labels::AbstractVector{NumberLabel}, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        1.0 * isequal(value, chosen)
    end
    result = theta * sum(column)
end
@kernel loop_count(theta::Float64, labels::AbstractVector{NumberLabel}, level) = result = begin
    s = 0.0
    for value in labels
        s += value != level ? 1.0 : 0.0
    end
    theta * s + length(labels)
end
@kernel label_at(theta::Float64, labels::AbstractVector{NumberLabel}, level, k::Int64) =
    result = theta * (labels[k] == level)
@kernel unwrapped_sum(theta::Float64, labels::AbstractVector{NumberLabel}) = result = begin
    s = 0.0
    for i in eachindex(labels)
        s += theta * unwrap(labels[i])
    end
    s
end
@kernel curried_count(theta::Float64, labels::AbstractVector{NumberLabel}, level) =
    result = theta * sum(isequal(level), labels)
# A label's position among given levels, 0 if absent: a program's own
# `@traceable` function, which the entry reads from its source.
@traceable function position_among(value, level_values)
    code = 0
    for j in eachindex(level_values)
        code = code == 0 && isequal(value, level_values[j]) ? j : code
    end
    code
end
@kernel number_codes(theta::Float64, labels::AbstractVector{NumberLabel}, known::Vector{Int64}) = begin
    codes = plate(labels, Ref(known)) do value, level_values
        position_among(value, level_values)
    end
    result = theta * sum(codes)
end
@kernel one_label(theta::Float64, label::NumberLabel, known::Vector{Int64}) = result = begin
    code = 0
    for j in eachindex(known)
        code = code == 0 && label == known[j] ? j : code
    end
    theta * code
end
# `in` and `∉` compare a label with `==`, as Julia's `in` does: a label among
# given numbers, and a number among the column's labels.
@kernel label_in(theta::Float64, labels::AbstractVector{NumberLabel}, known::Vector{Int64}) = result = begin
    s = 0.0
    for i in eachindex(labels)
        s += (labels[i] in known) + 2 * (labels[i] ∉ known)
    end
    theta * (s + 4 * (known[1] in labels) + 8 * (99 ∉ labels))
end
# Columns of text.
@kernel text_in(theta::Float64, labels::AbstractVector{<:CategoricalValue{String}},
                known::Vector{String}) = result = begin
    s = 0.0
    for i in eachindex(labels)
        s += (labels[i] in known) + 2 * (labels[i] ∉ known)
    end
    theta * (s + 4 * ("b" in labels) + 8 * ("zz" ∉ labels))
end
@kernel text_codes(theta::Float64, labels::AbstractVector{<:CategoricalValue{String}},
                   known::Vector{String}) = begin
    codes = plate(labels, Ref(known)) do value, level_values
        position_among(value, level_values)
    end
    result = theta * sum(codes)
end
@kernel text_literal(theta::Float64, labels::AbstractVector{<:CategoricalValue{String}},
                     known::Vector{String}) = result = begin
    s = 0.0
    for i in eachindex(labels)
        s += (labels[i] == "b") + 2 * (String(labels[i]) == known[1]) + 4 * (position_among(labels[i], known) > 0)
    end
    theta * s
end
# The same positions written with `findfirst` (0.2.135 and later): a label's
# among given levels, and a level's first in the column, 0 if absent.
@traceable function found_among(value, level_values)
    z = findfirst(isequal(value), level_values)
    z === nothing ? 0 : z
end
@kernel number_found(theta::Float64, labels::AbstractVector{NumberLabel}, known::Vector{Int64}) = begin
    codes = plate(labels, Ref(known)) do value, level_values
        found_among(value, level_values)
    end
    result = theta * sum(codes)
end
@kernel first_found(theta::Float64, labels::AbstractVector{NumberLabel}, level) = result = begin
    z = findfirst(isequal(level), labels)
    theta * (z === nothing ? 0 : z)
end
@kernel text_found(theta::Float64, labels::AbstractVector{<:CategoricalValue{String}},
                   known::Vector{String}) = begin
    codes = plate(labels, Ref(known)) do value, level_values
        found_among(value, level_values)
    end
    result = theta * sum(codes)
end
@kernel text_first(theta::Float64, labels::AbstractVector{<:CategoricalValue{String}},
                   known::Vector{String}) = result = begin
    z = findfirst(isequal(known[1]), labels)
    theta * (z === nothing ? 0 : z)
end
# Every position of a level in the column, and of a label among given text
# (`findall`, 0.2.149 and later): their number, first and sum.
@kernel all_found(theta::Float64, labels::AbstractVector{NumberLabel}, level) = result = begin
    rows = findall(isequal(level), labels)
    theta * (100 * length(rows) + sum(rows) + (isempty(rows) ? 0.5 : rows[1] / 8))
end
@kernel text_all(theta::Float64, labels::AbstractVector{<:CategoricalValue{String}},
                 known::Vector{String}) = result = begin
    rows = findall(isequal(known[1]), labels)
    among = findall(!=(known[1]), known)
    theta * (100 * length(rows) + sum(rows) + length(among) / 4 + sum(among) / 64)
end

const NUMBERS = categorical([30, 10, 20, 30, 20, 30])
const REORDERED = levels!(categorical([7, 3, 7, 5]), [7, 5, 3, 1])
const TEXT = levels!(categorical(["b", "a", "c", "b"]), ["c", "b", "a", "unused"])
const NO_NUMBERS = categorical(Int64[])
const NO_TEXT = categorical(String[])

label(x) = unwrap(x)
label(x::AbstractVector) = map(unwrap, x)

# Each case: its kernel, its inputs after `theta` and the WANT `result`.
const NUMBER_CASES = [
    ("== a number", equal_count, (; labels = NUMBERS, level = 30)),
    ("== a label", equal_count, (; labels = NUMBERS, level = NUMBERS[2])),
    ("== a label of reordered levels", equal_count, (; labels = REORDERED, level = REORDERED[2])),
    ("isequal to a number", isequal_count, (; labels = NUMBERS, level = 20)),
    ("isequal to a label", isequal_count, (; labels = REORDERED, level = REORDERED[1])),
    ("isequal over no labels", isequal_count, (; labels = NO_NUMBERS, level = 1)),
    ("a curried isequal of a number", curried_count, (; labels = NUMBERS, level = 30)),
    ("a curried isequal of a label", curried_count, (; labels = REORDERED, level = REORDERED[3])),
    ("!= in a loop", loop_count, (; labels = NUMBERS, level = NUMBERS[1])),
    ("!= in a loop over no labels", loop_count, (; labels = NO_NUMBERS, level = 3)),
    ("an indexed label", label_at, (; labels = NUMBERS, level = 20, k = 3)),
    ("unwrap", unwrapped_sum, (; labels = REORDERED)),
    ("codes among numbers", number_codes, (; labels = NUMBERS, known = [10, 20, 30])),
    ("codes beside an unknown label", number_codes, (; labels = REORDERED, known = [5, 7])),
    ("one label", one_label, (; label = NUMBERS[3], known = [30, 20, 10])),
    ("in and ∉ among numbers", label_in, (; labels = NUMBERS, known = [10, 30])),
    ("in and ∉ among reordered levels", label_in, (; labels = REORDERED, known = [5])),
    ("in and ∉ over no labels", label_in, (; labels = NO_NUMBERS, known = [1])),
    ("findfirst among numbers", number_found, (; labels = NUMBERS, known = [10, 20, 30])),
    ("findfirst beside an unknown label", number_found, (; labels = REORDERED, known = [5, 7])),
    ("findfirst of a number in the column", first_found, (; labels = NUMBERS, level = 20)),
    ("findfirst of a label in the column", first_found, (; labels = REORDERED, level = REORDERED[3])),
    ("findfirst of an absent number", first_found, (; labels = REORDERED, level = 99)),
    ("findfirst over no labels", first_found, (; labels = NO_NUMBERS, level = 1)),
    ("findall of a number in the column", all_found, (; labels = NUMBERS, level = 30)),
    ("findall of a label in the column", all_found, (; labels = REORDERED, level = REORDERED[1])),
    ("findall of an absent number", all_found, (; labels = REORDERED, level = 99)),
    ("findall over no labels", all_found, (; labels = NO_NUMBERS, level = 1)),
]
const TEXT_CASES = [
    ("codes among text", text_codes, (; labels = TEXT, known = ["c", "b", "a"])),
    ("codes over no labels", text_codes, (; labels = NO_TEXT, known = ["a"])),
    ("text compared with literals, String and given text", text_literal, (; labels = TEXT, known = ["a", "b"])),
    ("in and ∉ among text", text_in, (; labels = TEXT, known = ["a", "zz"])),
    ("in and ∉ over no text", text_in, (; labels = NO_TEXT, known = ["a"])),
    ("findfirst among text", text_found, (; labels = TEXT, known = ["c", "b", "a"])),
    ("findfirst beside unknown text", text_found, (; labels = TEXT, known = ["b", "zz"])),
    ("findfirst among text over no labels", text_found, (; labels = NO_TEXT, known = ["a"])),
    ("findfirst of text in the column", text_first, (; labels = TEXT, known = ["a"])),
    ("findfirst of absent text", text_first, (; labels = TEXT, known = ["zz"])),
    ("findfirst of text over no labels", text_first, (; labels = NO_TEXT, known = ["a"])),
    ("findall of text", text_all, (; labels = TEXT, known = ["b", "a", "zz"])),
    ("findall of absent text", text_all, (; labels = TEXT, known = ["zz", "zz"])),
    ("findall of text over no labels", text_all, (; labels = NO_TEXT, known = ["a"])),
]
types(data) = (; theta = Float64, map(typeof, data)...)
entry(spec, data, name) = cpp_entry(spec; have = (:theta, keys(data)...), want = :result,
                                     types = types(data), name)
native(spec, data) = prepare(spec; have = (:theta, keys(data)...), want = :result)
# The natively thrown exception, or `nothing`.
native_error(spec, data) = try
    native(spec, data)(0.5, values(data)...)
    nothing
catch e
    e
end

@testset "a categorical input keeps its type and crosses as its labels" begin
    for (name, spec, data) in [NUMBER_CASES; TEXT_CASES]
        e = entry(spec, data, :kernel)
        @test native(spec, data)(1.0, values(data)...) isa Float64
        # The C ABI takes the labels: numbers as a vector of numbers, text as labels.
        if any(x -> x isa AbstractVector && eltype(x) <: CategoricalValue{String}, values(data))
            @test e.record !== nothing
            @test occursin("const uint8_t* data;", cpp_header(e))
        else
            @test e.record === nothing
            @test all(i -> i.T <: Union{Int64,Float64,Vector{Int64}}, e.inputs)
        end
        @test e.labels == Symbol[k for k in keys(data) if data[k] isa Union{CategoricalValue,AbstractVector{<:CategoricalValue}}]
        # Neither the length nor the labels of a column reach the source.
        longer = map(x -> x isa AbstractVector{<:CategoricalValue} ? categorical(repeat(label(x), 40)) : x, data)
        @test entry(spec, longer, :kernel).source == e.source
    end
    e = entry(equal_count, (; labels = NUMBERS, level = 30), :group_rows)
    @test occursin("int group_rows(double rk_theta, const int64_t* rk_labels_data, int64_t rk_labels_size, " *
                   "int64_t rk_level, double* rk_result_data)", cpp_header(e))
    # The exception runtime takes a column of numbers as its numbers too.
    @test occursin("double group_rows(double rk_theta, const int64_t* rk_labels_data, int64_t rk_labels_size, " *
                   "int64_t rk_level)",
        cpp_source(equal_count; have = (:theta, :labels, :level), want = :result,
                   types = types((; labels = NUMBERS, level = 30)), name = :group_rows))
end

# Labels order by their array's levels, which a C++ entry does not hold, and
# other calls read the pool or compute with the stored number.
const ORDERED = categorical([30, 10, 20]; levels = [30, 20, 10], ordered = true)
@kernel label_below(theta::Float64, labels::AbstractVector{NumberLabel}, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        1.0 * (value < chosen)
    end
    result = theta * sum(column)
end
@kernel label_isless(theta::Float64, labels::AbstractVector{NumberLabel}, level) = begin
    column = plate(labels, Ref(level)) do value, chosen
        1.0 * isless(value, chosen)
    end
    result = theta * sum(column)
end
@kernel label_branch(theta::Float64, labels::AbstractVector{NumberLabel}, level) = result = begin
    s = 0.0
    for value in labels
        s += value >= level ? 1.0 : 2.0
    end
    theta * s
end
@kernel labels_below(theta::Float64, labels::AbstractVector{NumberLabel}, level) =
    result = theta * sum(labels .< level)
@kernel labels_first_below(theta::Float64, labels::AbstractVector{NumberLabel}, level) =
    result = theta * something(findfirst(<(level), labels), 0)
@kernel labels_maximum(theta::Float64, labels::AbstractVector{NumberLabel}, level) =
    result = theta * (maximum(labels) == level)
@kernel labels_sorted(theta::Float64, labels::AbstractVector{NumberLabel}, level) =
    result = theta * (sort(labels)[1] == level)
@kernel label_code(theta::Float64, labels::AbstractVector{NumberLabel}, level) =
    result = theta * levelcode(labels[1])
@kernel label_levels(theta::Float64, labels::AbstractVector{NumberLabel}, level) =
    result = theta * length(levels(labels))
@kernel label_plus(theta::Float64, labels::AbstractVector{NumberLabel}, level) = result = begin
    s = 0.0
    for value in labels
        s += theta * (value + 1)
    end
    s
end
@kernel labels_identical(theta::Float64, labels::AbstractVector{NumberLabel}, level) =
    result = theta * (labels[1] === level)

@testset "a C++ entry refuses $name of categorical labels" for (name, spec, message) in (
        ("<", label_below, "orders categorical labels by their array's levels"),
        ("isless", label_isless, "orders categorical labels by their array's levels"),
        (">= in a branch", label_branch, "orders categorical labels by their array's levels"),
        ("a broadcast <", labels_below, "orders categorical labels by their array's levels"),
        ("findfirst of a curried <", labels_first_below, "orders categorical labels by their array's levels"),
        ("maximum", labels_maximum, "orders categorical labels by their array's levels"),
        ("sort", labels_sorted, "orders categorical labels by their array's levels"),
        ("levelcode", label_code, "reads the categorical pool"),
        ("levels", label_levels, "reads the categorical pool"),
        ("arithmetic", label_plus, "is not translated: a C++ entry holds a categorical label as its number"),
        ("===", labels_identical, "compares a categorical label's pool and code"))
    data = (; labels = ORDERED, level = ORDERED[2])
    for runtime in (:portable, :exceptions)
        error = try
            cpp_source(spec; have = (:theta, :labels, :level), want = :result, types = types(data), runtime)
            nothing
        catch e
            e
        end
        @test error isa CppEmissionError
        @test occursin(message, sprint(showerror, error))
    end
end

@kernel any_count(theta::Float64, labels, level) = result = theta * length(labels)
@testset "a C++ entry refuses a categorical column it cannot carry: $name" for (name, data, message) in (
        ("missing labels", (; labels = categorical([1, missing, 2]), level = 1), "missing labels"),
        ("Char labels", (; labels = categorical(['a', 'b']), level = 'a'), "has no C++ representation"),
        ("a matrix", (; labels = categorical([1 2; 3 4]), level = 1), "a categorical vector is"))
    @test_throws CppEmissionError cpp_entry(any_count; have = (:theta, :labels, :level), want = :result,
                                            types = types(data))
    message_text = try
        cpp_entry(any_count; have = (:theta, :labels, :level), want = :result, types = types(data))
    catch e
        sprint(showerror, e)
    end
    @test occursin(message, message_text)
end

# Compiled checks. A record of a byte span or of an array, as the header lays it out.
struct Span{T}
    data::Ptr{T}
    length::Int64
end
span(a::Vector{T}) where {T} = Span{T}(isempty(a) ? Ptr{T}(0) : pointer(a), length(a))
const LabelSpans = Span{Span{UInt8}}
label_bytes(g) = [collect(codeunits(x)) for x in g]

function compile(dir, source, name; exceptions = false)
    file, library = joinpath(dir, name * ".cpp"), joinpath(dir, name * "." * Libdl.dlext)
    write(file, source)
    flags = exceptions ? String[] : ["-fno-exceptions"]
    run(`$(Sys.which("c++")) -std=c++17 -O1 -fPIC -shared -Wall -Werror $flags $file -o $library`)
    Libdl.dlopen(library)
end
# The status the portable runtime returns for a native exception.
status(e) = e === nothing ? 0 : e isa BoundsError ? 3 : error("no status for $e")
c_value(x) = x isa CategoricalValue ? unwrap(x) : x

# The scalar/vector C ABI of a column of numbers: `theta`, the labels'
# numbers, then the other inputs, and the result's address.
function call_numbers(f, data, theta; exceptions = false)
    labels = data[1] isa AbstractVector ? Int64.(label(data[1])) : Int64[]
    rest = c_value.(Tuple(data)[2:end])
    out = Ref(NaN)
    GC.@preserve labels begin
        p, n = isempty(labels) ? Ptr{Int64}(0) : pointer(labels), length(labels)
        code = if data[1] isa CategoricalValue
            ccall(f, Cint, (Float64, Int64, Ptr{Int64}, Int64, Ref{Float64}),
                  theta, unwrap(data[1]), pointer(data[2]), length(data[2]), out)
        elseif length(rest) == 0
            ccall(f, Cint, (Float64, Ptr{Int64}, Int64, Ref{Float64}), theta, p, n, out)
        elseif rest[1] isa Vector
            ccall(f, Cint, (Float64, Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ref{Float64}),
                  theta, p, n, pointer(rest[1]), length(rest[1]), out)
        elseif length(rest) == 1
            ccall(f, Cint, (Float64, Ptr{Int64}, Int64, Int64, Ref{Float64}), theta, p, n, rest[1], out)
        else
            ccall(f, Cint, (Float64, Ptr{Int64}, Int64, Int64, Int64, Ref{Float64}), theta, p, n, rest[1], rest[2], out)
        end
        (code, out[])
    end
end
# The exception runtime's entry returns the value and throws; its wrapper
# (`status_wrapper`) has the portable entry's signature.
function status_wrapper(name, spec, data)
    params = ["double theta"]
    args = ["theta"]
    for (k, x) in pairs(data)
        if x isa AbstractVector
            push!(params, "const int64_t* $(k)_data", "int64_t $(k)_size")
            push!(args, "$(k)_data", "$(k)_size")
        else
            push!(params, "int64_t $k")
            push!(args, string(k))
        end
    end
    """
    extern "C" int $(name)_status($(join(params, ", ")), double* out) {
      try { *out = $name($(join(args, ", "))); return 0; }
      catch (const std::out_of_range&) { return 3; }
      catch (...) { return 99; }
    }
    """
end

@testset "a column of numbers matches native Julia in both C++ runtimes" begin
    if Sys.which("c++") === nothing
        @test_skip "compiled categorical checks need a C++17 compiler"
    else
        cases = [(name, spec, data, Symbol(:k, j)) for (j, (name, spec, data)) in enumerate(NUMBER_CASES)]
        # An index past the column is Julia's BoundsError, status 3.
        push!(cases, ("an index past the column", label_at, (; labels = NUMBERS, level = 20, k = 7), :past))
        mktempdir() do dir
            portable = compile(dir, join((entry(spec, data, name).source for (_, spec, data, name) in cases), "\n"),
                               "portable")
            exceptions = compile(dir, join((cpp_source(spec; have = (:theta, keys(data)...), want = :result,
                                                       types = types(data), name) * status_wrapper(name, spec, data)
                                            for (_, spec, data, name) in cases), "\n"), "exceptions"; exceptions = true)
            try
                for (name, spec, data, cname) in cases, theta in (0.5, -2.0)
                    expected = native_error(spec, data)
                    value = expected === nothing ? native(spec, data)(theta, values(data)...) : NaN
                    for (library, entry_name) in ((portable, cname), (exceptions, Symbol(cname, :_status)))
                        code, got = call_numbers(Libdl.dlsym(library, entry_name), data, theta)
                        @test code == status(expected)
                        expected === nothing && @test got === value
                    end
                end
            finally
                Libdl.dlclose(portable)
                Libdl.dlclose(exceptions)
            end
        end
    end
end

@testset "a column of text matches native Julia through the record ABI" begin
    if Sys.which("c++") === nothing
        @test_skip "compiled categorical checks need a C++17 compiler"
    else
        mktempdir() do dir
            names = [Symbol(:t, j) for j in eachindex(TEXT_CASES)]
            library = compile(dir, join((entry(spec, data, n).source for ((_, spec, data), n) in zip(TEXT_CASES, names)),
                                        "\n"), "text")
            try
                for ((name, spec, data), n) in zip(TEXT_CASES, names), theta in (0.5, 3.0)
                    a, b = label_bytes(label(data.labels)), label_bytes(data.known)
                    rows, keys = span.(a), span.(b)
                    out = Ref(NaN)
                    GC.@preserve a b rows keys begin
                        @test ccall(Libdl.dlsym(library, n), Cint, (Ref{Tuple{Float64,LabelSpans,LabelSpans}}, Ref{Float64}),
                                    (theta, span(rows), span(keys)), out) == 0
                    end
                    @test out[] === native(spec, data)(theta, values(data)...)
                end
            finally
                Libdl.dlclose(library)
            end
        end
    end
end

# A row's position in a level table, as a regression model's factor coding
# computes it in its data entry. `Int` of the position of a label the table
# lacks, `nothing`, is Julia's MethodError: status 10 in the portable runtime,
# a thrown message in the exception runtime.
@kernel table_codes(values, level_values) = begin
    indices = plate(values) do value
        Int(findfirst(isequal(value), level_values))
    end
end
const TABLE_CASES = [
    ("text", ["b", "a", "c", "a"], ["a", "b", "c"]),
    ("a categorical column of text", levels!(categorical(["b", "a", "c", "a"]), ["c", "b", "a"]), ["a", "b", "c"]),
    ("integers", [20, 10, 30, 10], [10, 20, 30]),
    ("text with a label the table lacks", ["b", "zz"], ["a", "b", "c"]),
    ("a categorical column with a label the table lacks", categorical(["zz", "a"]), ["a", "b"]),
    ("integers with one the table lacks", [20, 99], [10, 20, 30]),
    ("no text", String[], ["a"]),
    ("no labels", categorical(String[]), ["a"]),
    ("no integers", Int64[], [10]),
]
table_types(values, level_values) = (; values = typeof(values), level_values = typeof(level_values))
table_entry(values, level_values, name) = cpp_entry(table_codes; have = (:values, :level_values), want = :indices,
                                                    types = table_types(values, level_values), name)
# The portable record ABI of text or labels: both inputs as spans of byte
# spans, the result as data, capacity and length.
function call_text_table(f, values, level_values)
    a, b = label_bytes(label(values)), label_bytes(level_values)
    rows, keys = span.(a), span.(b)
    out = fill(Int64(-99), length(values) + 1)
    result = Ref((pointer(out), Int64(length(out)), Int64(-1)))
    code = GC.@preserve a b rows keys out ccall(f, Cint,
        (Ref{Tuple{LabelSpans,LabelSpans}}, Ref{Tuple{Ptr{Int64},Int64,Int64}}), (span(rows), span(keys)), result)
    code, out[1:max(result[][3], 0)]
end
function call_integer_table(f, values, level_values)
    out, len = fill(Int64(-99), length(values) + 1), Ref(Int64(-1))
    code = ccall(f, Cint, (Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ref{Int64}),
                 values, length(values), level_values, length(level_values), out, length(out), len)
    code, out[1:max(len[], 0)]
end
# The exception runtime's entry returns the result's length and throws; this
# wrapper returns 10 with the thrown message.
exception_table_wrapper(name) = """
extern "C" int $(name)_status(const int64_t* v, int64_t nv, const int64_t* l, int64_t nl, int64_t* out,
                             int64_t capacity, int64_t* length, char* message, int64_t message_capacity) {
  try { *length = $name(v, nv, l, nl, out, capacity); return 0; }
  catch (const std::exception& e) { std::snprintf(message, message_capacity, "%s", e.what()); return 10; }
  catch (...) { return 99; }
}
"""
function call_exception_table(f, values, level_values)
    out, len, message = fill(Int64(-99), length(values) + 1), Ref(Int64(-1)), zeros(UInt8, 256)
    code = ccall(f, Cint, (Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ref{Int64}, Ptr{UInt8}, Int64),
                 values, length(values), level_values, length(level_values), out, length(out), len, message,
                 length(message))
    code, out[1:max(len[], 0)], GC.@preserve(message, unsafe_string(pointer(message)))
end

@testset "a level table codes rows with findfirst, as native Julia does" begin
    native = prepare(table_codes; have = (:values, :level_values), want = :indices)
    # The search is a loop at run time: neither the column's length nor the
    # table's reaches the source.
    for (_, values, level_values) in TABLE_CASES[1:3]
        longer = values isa AbstractVector{<:CategoricalValue} ? categorical(repeat(label(values), 40)) :
                 repeat(values, 40)
        @test table_entry(longer, [level_values; level_values], :codes).source ==
              table_entry(values, level_values, :codes).source
    end
    if Sys.which("c++") === nothing
        @test_skip "compiled categorical checks need a C++17 compiler"
    else
        names = [Symbol(:codes, j) for j in eachindex(TABLE_CASES)]
        integer = [values isa Vector{Int64} for (_, values, _) in TABLE_CASES]
        mktempdir() do dir
            portable = compile(dir, join((table_entry(values, level_values, n).source
                                          for ((_, values, level_values), n) in zip(TABLE_CASES, names)), "\n"),
                               "tables")
            # The exception runtime takes vectors of numbers, so the integer cases.
            exceptions = compile(dir, "#include <cstdio>\n" * join((cpp_source(table_codes; have = (:values, :level_values),
                                                                       want = :indices, name = n,
                                                                       types = table_types(values, level_values)) *
                                                            exception_table_wrapper(n)
                                                            for ((_, values, level_values), n, int) in
                                                                zip(TABLE_CASES, names, integer) if int), "\n"),
                                 "table_exceptions"; exceptions = true)
            try
                for (j, ((name, values, level_values), n, int)) in enumerate(zip(TABLE_CASES, names, integer))
                    expected = try native(values, level_values) catch e; e end
                    j <= 3 && @test expected == [2, 1, 3, 1]
                    f = Libdl.dlsym(portable, n)
                    code, got = int ? call_integer_table(f, values, level_values) :
                                      call_text_table(f, values, level_values)
                    if expected isa MethodError
                        @test code == 10
                    else
                        @test code == 0 && got == expected
                    end
                    if int
                        code, got, message = call_exception_table(Libdl.dlsym(exceptions, Symbol(n, :_status)),
                                                                  values, level_values)
                        if expected isa MethodError
                            @test code == 10 && startswith(message, "MethodError: no method matching Int64(::Nothing)")
                        else
                            @test code == 0 && got == expected
                        end
                    end
                end
            finally
                Libdl.dlclose(portable)
                Libdl.dlclose(exceptions)
            end
        end
    end
end

@testset "the R bindings take a factor only for a categorical port" begin
    R, Rscript = Sys.which("R"), Sys.which("Rscript")
    if Sys.which("c++") === nothing || R === nothing || Rscript === nothing
        @test_skip "R binding checks need a C++17 compiler, R and Rscript"
    else
        numbers = entry(number_codes, (; labels = NUMBERS, known = [10, 20, 30]), :r_numbers)
        text = entry(text_codes, (; labels = TEXT, known = ["c", "b", "a"]), :r_text)
        plain = entry(number_codes, (; labels = NUMBERS, known = [10, 20, 30]), :r_plain)
        @test occursin("rk_r_labels(", cpp_r_bindings(numbers))
        mktempdir() do dir
            source, bindings = joinpath(dir, "labels.cpp"), joinpath(dir, "labels_bindings.c")
            write(source, join((numbers.source, text.source), "\n"))
            write(bindings, cpp_r_bindings([numbers, text]))
            run(addenv(`$R CMD SHLIB -o $(joinpath(dir, "labels." * Libdl.dlext)) $source $bindings`,
                       "PKG_CXXFLAGS" => "-std=c++17"))
            script = joinpath(dir, "check.R")
            write(script, """
                dyn.load(commandArgs(TRUE)[1])
                f <- factor(c(30, 10, 20, 30, 20, 30))
                cat(.Call("rk_r_r_numbers", list(theta = 0.5, labels = f, known = c(10, 20, 30))), "\\n")
                cat(.Call("rk_r_r_numbers", list(theta = 0.5, labels = c(30, 10, 20, 30, 20, 30), known = c(10, 20, 30))), "\\n")
                cat(.Call("rk_r_r_text", list(theta = 2, labels = factor(c("b", "a", "c", "b")), known = c("c", "b", "a"))), "\\n")
                cat(.Call("rk_r_r_text", list(theta = 2, labels = c("b", "a", "c", "b"), known = c("c", "b", "a"))), "\\n")
                cat(tryCatch(.Call("rk_r_r_numbers", list(theta = 1, labels = factor(c("x", "10")), known = 10)),
                             error = function(e) conditionMessage(e)), "\\n")
                # Only the categorical argument reads labels from a factor.
                score <- function(theta, known) tryCatch(
                    .Call("rk_r_r_numbers", list(theta = theta, labels = f, known = known)),
                    error = function(e) conditionMessage(e))
                known <- ordered(c(10, 20, 30))
                cat(score(f[1], as.integer(known)), "\\n")
                cat(score(1, known), "\\n")
                cat(score(0.5, as.numeric(as.character(known))), "\\n")
                cat(score(1, as.integer(known)), "\\n")
                """)
            lines = split(read(`$Rscript --vanilla $script $(joinpath(dir, "labels." * Libdl.dlext))`, String), '\n')
            n = native(number_codes, (; labels = NUMBERS, known = [10, 20, 30]))(0.5, NUMBERS, [10, 20, 30])
            t = native(text_codes, (; labels = TEXT, known = ["c", "b", "a"]))(2.0, TEXT, ["c", "b", "a"])
            @test parse(Float64, lines[1]) == n
            @test parse(Float64, lines[2]) == n
            @test parse(Float64, lines[3]) == t
            @test parse(Float64, lines[4]) == t
            @test occursin("has the level 'x', which is not a number", lines[5])
            @test occursin("r_numbers: input 'theta' is a factor", lines[6])
            @test occursin("r_numbers: input 'known' is a factor", lines[7])
            @test parse(Float64, lines[8]) == n
            @test parse(Float64, lines[9]) == 0 # codes 1, 2, 3 match none of the labels
        end
    end
end

@testset "the WebAssembly bindings take the labels" begin
    sysroot = get(ENV, "RK_WASI_SYSROOT", "")
    node, wclang, wclangxx = Sys.which("node"), Sys.which("clang-21"), Sys.which("clang++-21")
    wasmld = something(Sys.which("wasm-ld-21"), Sys.which("wasm-ld"), Some(nothing))
    if isempty(sysroot) || node === nothing || wclang === nothing || wclangxx === nothing || wasmld === nothing
        @test_skip "WebAssembly bindings need RK_WASI_SYSROOT, clang-21, wasm-ld and Node"
    else
        numbers = (; labels = NUMBERS, known = [10, 20, 30])
        text = (; labels = TEXT, known = ["c", "b", "a"])
        scalar = (; label = NUMBERS[3], known = [30, 20, 10])
        bounds = (; labels = NUMBERS, level = 20, k = 7)
        entries = [entry(number_codes, numbers, :w_numbers), entry(text_codes, text, :w_text),
                   entry(one_label, scalar, :w_one), entry(label_at, bounds, :w_at)]
        mktempdir() do dir
            target = ["--target=wasm32-wasip1", "--sysroot=$sysroot"]
            cxx = [target; "-nostdinc++"; "-isystem"; joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1");
                   "-fno-exceptions"; "-std=c++17"; "-O2"]
            unit = joinpath(dir, "unit.cpp")
            write(unit, join(getfield.(entries, :source), "\n"))
            run(`$wclangxx $cxx -c $unit -o $(joinpath(dir, "kernel.o"))`)
            bindings = cpp_wasm_bindings(entries)
            write(joinpath(dir, "shim.c"), bindings.c)
            write(joinpath(dir, "bindings.mjs"), bindings.js)
            run(`$wclang $target -O2 -c $(joinpath(dir, "shim.c")) -o $(joinpath(dir, "shim.o"))`)
            module_path = joinpath(dir, "module.wasm")
            lib = joinpath(sysroot, "lib", "wasm32-wasip1")
            run(`$wasmld --no-entry -o $module_path $(joinpath(dir, "kernel.o")) $(joinpath(dir, "shim.o"))
                 $(joinpath(lib, "noeh", "libc++abi.a")) $(joinpath(lib, "libc.a"))`)
            driver = joinpath(dir, "driver.mjs")
            write(driver, raw"""
                import { readFileSync } from 'node:fs';
                import { bind, RKEntryError } from './bindings.mjs';
                const module = await WebAssembly.compile(readFileSync(process.argv[2]));
                const imports = {};
                for (const { module: m, name } of WebAssembly.Module.imports(module)) {
                  imports[m] ??= {};
                  imports[m][name] = () => { throw new Error(`import ${m}.${name} called`); };
                }
                const rk = bind((await WebAssembly.instantiate(module, imports)).exports);
                const fails = (f) => { try { f(); return 'NO ERROR'; } catch (e) { return e instanceof RKEntryError ? e.status : e.message; } };
                console.log(rk.w_numbers({ theta: 0.5, labels: [30, 10, 20, 30, 20, 30], known: [10, 20, 30] }));
                console.log(rk.w_text({ theta: 2, labels: ['b', 'a', 'c', 'b'], known: ['c', 'b', 'a'] }));
                console.log(rk.w_one({ theta: 1.5, label: 20, known: [30, 20, 10] }));
                console.log(rk.w_at({ theta: 1, labels: [30, 10, 20, 30, 20, 30], level: 20, k: 3 }));
                console.log(fails(() => rk.w_at({ theta: 1, labels: [30, 10, 20, 30, 20, 30], level: 20, k: 7 })));
                """)
            lines = split(read(`$node $driver $module_path`, String), '\n')
            @test parse(Float64, lines[1]) == native(number_codes, numbers)(0.5, values(numbers)...)
            @test parse(Float64, lines[2]) == native(text_codes, text)(2.0, values(text)...)
            @test parse(Float64, lines[3]) == native(one_label, scalar)(1.5, values(scalar)...)
            @test parse(Float64, lines[4]) == native(label_at, bounds)(1.0, NUMBERS, 20, 3)
            @test native_error(label_at, bounds) isa BoundsError
            @test lines[5] == "3"
        end
    end
end

end
