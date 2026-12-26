module CppTablesTests

# Data preparation that `cpp_source` refused until 0.2.96 (`src/cpp_collections.jl`,
# `src/cpp_tables.jl`): `zip`, loops and comprehensions that destructure tuples,
# vectors of tuples and their order (`sort`, `sort!`, `sortperm`, `by`,
# `searchsortedlast`), `Dict` and `Set`, a local function that lengthens the
# caller's vectors, `(; a, b) = x`, a module's `const` integer code, `iszero` and
# `>(c)`; from 0.2.110 string keys and values, `ismissing` and a portable message
# interpolating a vector; from 0.2.117 `(; a, b) = x` directly in a kernel
# statement's block. Each emitted kernel is compiled and compared with the
# native `prepare` of the same kernel, its errors with Julia's.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError

const BOTH = Pair{Symbol,Any}[]      # both runtimes
const PORTABLE = Pair{Symbol,Any}[]  # the exception runtime refuses a tuple holding arrays
const EXCEPTIONS = Pair{Symbol,Any}[]  # the portable runtime computes no string
macro form(list, name, body)
    esc(quote
        @kernel $name(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
            result = begin
                $body
            end
        end
        push!($list, $(QuoteNode(name)) => $name)
    end)
end

const MARK = 2
const SCALE = 2.0
SHIFT = 1

# `zip` stops at its shortest part; a loop or a comprehension destructures.
@form BOTH zipped [a * b for (a, b) in zip(x, k)]
@form BOTH zip_collected begin
    pairs = collect(zip(k, x))
    [1.0 * p[1] + p[2] for p in pairs]
end
@form BOTH zip_loop begin
    total = 0.0
    for (a, (b, c)) in zip(x, zip(k, x))
        total += a * b - c
    end
    [total]
end
@form BOTH enumerated begin
    e = collect(enumerate(x))
    [i + v for (i, v) in e]
end
@form BOTH three_parts [a + b * c for (a, b, c) in zip(x, k, 1:n)]

# Vectors of tuples, ordered as Julia's `isless` orders them: field by field,
# NaN after every number and -0.0 before 0.0.
@form BOTH sorted_tuples begin
    s = sort(collect(zip(k, x)))
    [10.0 * a + b for (a, b) in s]
end
@form BOTH sorted_in_place begin
    s = collect(zip(x, k))
    sort!(s)
    [a + b for (a, b) in s]
end
@form BOTH sorted_by begin
    s = collect(zip(k, x))
    sort!(s; by = t -> (t[2], -t[1]))
    [10.0 * a + b for (a, b) in s]
end
@form BOTH sorted_by_new [10.0 * a + b for (a, b) in sort(collect(zip(k, x)); by = t -> t[1])]
@form BOTH permutation 1.0 .* vcat(sortperm(x), sortperm(k), sortperm(x; by = v -> -v))
@form BOTH unique_first [10.0 * a + b for (a, b) in unique(collect(zip(k, k .% 2)))]
@form BOTH unique_sorted [10.0 * a + b for (a, b) in sort!(unique(collect(zip(k, k .% 2))))]
@form BOTH last_positions begin
    s = sort(k)
    t = sort(collect(zip(k, k)))
    vcat([1.0 * searchsortedlast(s, j) for j in 0:4], [1.0 * searchsortedlast(t, (j, j)) for j in 0:3],
         [1.0 * searchsortedfirst(t, (j, j)) for j in 0:3],
         [1.0 * searchsortedlast(sort(x), v) for v in [-1.0, 0.25, NaN]])
end
@form BOTH pushed_tuples begin
    t = Tuple{Float64,Int64}[]
    for (a, b) in zip(x, k)
        push!(t, (a, b))
    end
    push!(t, (1, 2))
    [a * b for (a, b) in sort(t)]
end

# Tables. A missing key is Julia's KeyError, status 3.
@form BOTH counted begin
    d = Dict{Int64,Float64}()
    for (a, b) in zip(k, x)
        d[a] = get(d, a, 0.0) + b
    end
    ks = sort!(collect(keys(d)))
    vcat(1.0 .* ks, [d[q] for q in ks])
end
@form BOTH tuple_keys begin
    d = Dict{Tuple{Float64,Int64},Float64}()
    for (a, b) in zip(x, k)
        key = (a, b % 2)
        d[key] = get(d, key, 0.0) + 1.0
    end
    vcat([10.0 * a + b for (a, b) in sort!(collect(keys(d)))], sort(collect(values(d))))
end
@form BOTH generated begin
    codes = Dict(v => i for (i, v) in enumerate(sort!(unique(k))))
    1.0 .* getindex.(Ref(codes), k)
end
@form BOTH missing_key begin
    d = Dict(zip(k, x))
    [d[j] for j in 1:3]
end
@form BOTH counts begin
    d = Dict{Int64,Int64}()
    for j in k
        d[j] = get!(d, j, 10) + 1
    end
    [1.0 * length(d), 1.0 * haskey(d, 1), 1.0 * isempty(d), 1.0 * get(d, 1, 0)]
end
# Keys compare as `isequal` does: NaN is one key, -0.0 is not 0.0.
@form BOTH float_keys begin
    d = Dict{Float64,Int64}()
    for v in x
        d[v] = get(d, v, 0) + 1
    end
    ks = sort!(collect(keys(d)))
    vcat(ks, [1.0 * d[q] for q in ks])
end
# Many keys move the table to larger blocks.
@form BOTH many_keys begin
    d = Dict{Int64,Float64}()
    for j in 1:40n
        d[j % (13n + 1)] = j
    end
    vcat(1.0 * length(d), sort!(collect(values(d))))
end
@form BOTH sets begin
    s = Set(k)
    t = Set(2v for v in x)
    vcat([1.0 * (j in s) for j in 0:4], [1.0 * (v in t) for v in x], 1.0 * length(s))
end
@form BOTH set_grown begin
    s = Set{Int64}()
    for j in k
        push!(s, 2j)
    end
    1.0 .* sort!(collect(s))
end
# `ismissing` of a value whose type excludes `Missing` is `false`, decided
# while translating, as `isnothing` is: a cell-label check of a row partition
# (snag `cpp-source-ismis-3a1d029b`).
@form BOTH never_missing begin
    seen = Dict{eltype(k),Int64}()
    repeated = false
    for i in eachindex(k)
        if ismissing(k[i]) || haskey(seen, k[i])
            repeated = true
        end
        seen[k[i]] = i
    end
    [1.0 * repeated, 1.0 * ismissing(n), 1.0 * !ismissing(x), 1.0 * length(seen)]
end
# String keys and values compare by their bytes; sorted, they are in Julia's
# `isless` order, field by field in a tuple.
@form BOTH string_keys begin
    d = Dict{String,Int64}()
    named = Dict{Int64,String}()
    tagged = Dict{Tuple{String,Int64},Int64}()
    for (i, j) in enumerate(k)
        key = j == 1 ? "a" : j == 2 ? "a\0" : j == 3 ? "é" : isodd(j) ? "" : "b"
        d[key] = get(d, key, 0) + i
        named[j] = isodd(j) ? "odd" : "even"
        tagged[(key, j % 2)] = i
    end
    ks = sort!(collect(keys(d)))
    vs = sort(collect(values(named)))
    vcat([1.0 * d[q] for q in ks], 1.0 * searchsortedfirst(ks, ""), 1.0 * searchsortedfirst(ks, "a\0"),
         1.0 * searchsortedfirst(ks, "é"), 1.0 * searchsortedfirst(ks, "z"), 1.0 * length(d),
         1.0 * haskey(d, "a"), 1.0 * get(d, "zz", -1), 1.0 * searchsortedfirst(vs, "odd"),
         1.0 * (get(named, 1, "none") == "odd"),
         [10.0 * searchsortedfirst(ks, s) + j for (s, j) in sort!(collect(keys(tagged)))])
end

# The exception runtime computes a string; the portable one keeps an
# interpolation as an error message and refuses it as a key (`Refused.message_key`).
@form EXCEPTIONS computed_keys begin
    d = Dict{String,Int64}()
    for (i, j) in enumerate(k)
        d["cell-$(j)"] = get(d, "cell-$(j)", 0) + i
    end
    ks = sort!(collect(keys(d)))
    vcat([1.0 * d[q] for q in ks], 1.0 * searchsortedfirst(ks, "cell-3"), 1.0 * haskey(d, "cell-$(n)"))
end

# A local function that lengthens the caller's vectors runs at each call, its
# arguments evaluated first.
@form BOTH helper begin
    low = Float64[]
    high = Float64[]
    record!(a, b) = begin
        a < 0 && error("negative entry")
        push!(low, min(a, b))
        push!(high, max(a, b))
    end
    for (a, b) in zip(x, k)
        record!(abs(a), 1.0 * b)
        record!(1.0 * b, abs(a))
    end
    vcat(low, high)
end
# Calls in a conditional's arm and after `&&`.
@form BOTH helper_arms begin
    kept = Float64[]
    keep!(v) = push!(kept, 2v)
    for v in x
        v > 0 && keep!(v)
        if v < -1
            keep!(-v)
        elseif v == 0.25
            keep!(v)
            keep!(v)
        end
    end
    kept
end
# The function reads the caller's `count` as it is at each call.
@form BOTH helper_counter begin
    out = Float64[]
    count = 0
    note!(v) = push!(out, v + count)
    for v in x
        count += 1
        note!(v)
    end
    out
end
@form BOTH helper_tables begin
    seen = Dict{Int64,Int64}()
    order = Int64[]
    see!(j) = begin
        haskey(seen, j) || push!(order, j)
        seen[j] = get(seen, j, 0) + 1
    end
    foreach_value = 0
    for j in k
        see!(j)
        foreach_value += 1
    end
    vcat(1.0 .* order, [1.0 * seen[j] for j in order], 1.0 * foreach_value)
end
# An anonymous function beside the helper, as a `by` keyword.
@form BOTH helper_beside_lambda begin
    pairs_seen = Tuple{Float64,Int64}[]
    note!(v, j) = push!(pairs_seen, (v, j))
    for (v, j) in zip(x, k)
        note!(v, j)
    end
    sort!(pairs_seen; by = t -> t[2])
    [first(t) for t in pairs_seen]
end
@form BOTH named_function begin
    scaled(v) = v * n
    shifted(v::Float64) = scaled(v) + 1.0
    [shifted(v) for v in x]
end

# `(; a, b) = x`, a module's `const` integer code, `iszero` and `>(c)`.
@traceable function bounds_of(v)
    (; low, high) = (low = minimum(v), high = maximum(v))
    [low, high]
end
@form BOTH properties bounds_of(x)
@form BOTH constant_code [1.0 * (j == MARK) for j in k]
@form BOTH zero_tests [1.0 * iszero(v) + 2.0 * isone(v) for v in x]
@form BOTH fixed vcat(1.0 * all(>(0), k), 1.0 * any(>=(MARK), k), 1.0 * all(<(1.0), x))
@traceable bounded(v::AbstractVector{<:Integer}) = 1.0 .* v
@form BOTH bounded_type bounded(k)

# A tuple holding arrays.
@traceable split_signs(v) = (; negative = v[v .< 0], positive = v[v .>= 0])
@traceable function signs_of(v)
    (; negative, positive) = split_signs(v)
    vcat(positive, negative)
end
@form PORTABLE destructured signs_of(x)
# `(; a, b) = x` directly in a kernel statement's block, from 0.2.117. Julia's
# macro hygiene qualified its names as globals of the module, so native
# preparation failed too (todo 052nxfj). Names in another order than the
# fields; in a loop body; typed; in a `let`; as a loop's variable.
@traceable spread(v) = (; low = minimum(v), high = maximum(v), count = length(v))
@form BOTH block_properties begin
    (; high, low) = spread(x)
    [high, low, high - low]
end
@form PORTABLE block_destructured begin
    (; positive, negative) = split_signs(x)
    vcat(negative, positive)
end
@form BOTH block_property_loop begin
    total = 0.0
    for j in k
        (; low, count) = spread([1.0 * j, x[j]])
        total += low * count
    end
    [total]
end
@form BOTH block_typed_properties begin
    (; low::Float64, count::Int64) = spread(x)
    [low, 1.0 * count]
end
@form BOTH block_let_properties let (; high, count) = spread(x), scaled = high * count
    [scaled, high]
end
@form BOTH block_property_iteration begin
    total = 0.0
    for (; low, high) in [(; low = -v, high = 2v) for v in x]
        total += high - low
    end
    [total]
end
# A portable message keeps its authored text, so it may interpolate a vector,
# as a label check reports the labels it read; the exception runtime, which
# prints its message, refuses it.
@form PORTABLE vector_message begin
    all(>(0), k) || error("labels must be positive: $(k)")
    1.0 .* k
end

const X = [-1.25, 0.25, 0.75, 2.0, 1.0, -0.5]
const CASES = [(X, 3, [3, 1, 1]), (X, 3, [2, 1]), (X, 3, Int64[]), (X, 3, [4, 7]), (X, 3, [0]),
               ([1.0, 2.0], 1, [2, 1]), ([2.0, -3.0, 4.0, 5.0, 6.0], 2, [5]), (Float64[], 0, Int64[]),
               (Float64[], 0, [1]), ([NaN, -0.0, 0.0, NaN, 1.0, 0.0], 2, [1, 1, 2, 3, 2, 1]),
               ([0.5, 0.5, 0.25, 0.5], 4, [2, 2, 1, 2]),
               # Enough distinct and repeated keys that a table grows inside a loop.
               ([mod(5j, 17) - 8.0 for j in 1:41], 7, [mod(7j, 23) + 1 for j in 1:41]),
               (collect(1.0:41.0) ./ 4, 3, collect(41:-1:1))]

status_of(::BoundsError) = 3
status_of(::KeyError) = 3
status_of(::InexactError) = 7
# An empty minimum raises MethodError on Julia 1.10 and ArgumentError on
# 1.13. Both C++ runtimes report the same empty reduction as status 10.
status_of(err::ArgumentError) = err.msg == ReactiveKernelsCpp._CPP_EMPTY_REDUCTION ? 10 : 1
status_of(::ErrorException) = 10
status_of(::MethodError) = 10        # Julia's reduction over no entries
status_of(err) = throw(err)

const CHECKED = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::domain_error&) { return 7; }
  catch (const std::exception&) { return 10; }
  catch (...) { return 99; }
}
"""
checked(name) = """
extern "C" int checked_$name(const double* x, int64_t nx, int64_t n, const int64_t* k, int64_t nk,
                             double* out, int64_t capacity, int64_t* length) {
  return rk_checked([&] { *length = $name(x, nx, n, k, nk, out, capacity); });
}
"""

function compiled(f, sources; flags = String[])
    compiler = Sys.which("c++")
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(name -> Libdl.dlsym(handle, name))
        finally
            Libdl.dlclose(handle)
        end
    end
end

# A row partition by string labels, as BRM's grouped reads compute it from
# portable `Vector{String}` inputs: each row's cell position, 0 for a label
# no cell has, then each label's rank among the sorted cell labels.
@kernel label_rows(cells::Vector{String}, rows::Vector{String}) = positions = begin
    seen = Dict{eltype(cells),Int64}()
    unique_labels = true
    for c in eachindex(cells)
        if ismissing(cells[c]) || haskey(seen, cells[c])
            unique_labels = false
        end
        seen[cells[c]] = c
    end
    unique_labels || throw(ArgumentError("each cell needs its own label, got $(cells)"))
    levels = sort!(collect(keys(seen)))
    out = zeros(Int64, length(rows) + length(cells))
    for r in eachindex(rows)
        out[r] = get(seen, rows[r], 0)
    end
    for c in eachindex(cells)
        out[length(rows) + c] = searchsortedfirst(levels, cells[c])
    end
    out
end
struct VectorRecord{T}
    data::Ptr{T}
    length::Int64
end
record(a::Vector) = VectorRecord(pointer(a), Int64(length(a)))
const Labels = VectorRecord{VectorRecord{UInt8}}

function entry(fn, x, n, k)
    out, len = fill(-99.0, 512), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), n, k, length(k), out, 512, len)
    status, status == 0 ? out[1:len[]] : nothing
end

# Refusals, each with the requirement it keeps.
module Refused
using ReactiveKernels, ReactiveKernelsCpp
const RATE = 0.5
LIMIT = 3
# Julia iterates a Dict in the order of its own hash function, which the
# generated code does not reproduce.
@kernel hash_order(k::Vector{Int64}) = begin
    result = begin
        d = Dict(j => 1.0 * j for j in k)
        [v for v in values(d)]
    end
end
# The function's body runs at its call, where the loop's `s` hides the `s`
# the function reads.
@kernel hidden(x::Vector{Float64}) = begin
    result = begin
        out = Float64[]
        s = 2.0
        add!(v) = push!(out, v * s)
        for s in x
            add!(s)
        end
        out
    end
end
# A number a model may vary stays an input: a float constant and a global
# that is not `const`.
@kernel float_constant(x::Vector{Float64}) = begin
    result = x .* RATE
end
@kernel varying_global(k::Vector{Int64}) = begin
    result = 1.0 .* (k .+ LIMIT)
end
# A second name would miss later insertions.
@kernel second_name(k::Vector{Int64}) = begin
    result = begin
        d = Dict{Int64,Float64}()
        e = d
        d[1] = 2.0
        [e[1]]
    end
end
# A portable message keeps its authored text, so "c$(i)" would make every
# key one; the exception runtime computes it (`computed_keys`).
@kernel message_key(k::Vector{Int64}) = begin
    result = begin
        d = Dict{String,Int64}()
        for j in k
            d["c$(j)"] = j
        end
        [1.0 * length(d)]
    end
end
# A key converts only where its type is the table's: Julia finds a key of
# another type by `isequal` and `hash`, not by conversion.
@kernel other_key(x::Vector{Float64}) = begin
    result = begin
        d = Dict{Float64,Float64}()
        d[1] = 2.0
        [d[1.0]]
    end
end
end

@testset "C++ tables, tuples and local functions" begin
    @testset "refused ($runtime)" for runtime in (:portable, :exceptions)
        @test_throws "follows Julia's hash order" cpp_source(Refused.hash_order; want = :result, runtime)
        @test_throws "which a scope around its call binds anew" cpp_source(Refused.hidden; want = :result, runtime)
        @test_throws "global numerical value `RATE` must remain a runtime HAVE input" cpp_source(
            Refused.float_constant; want = :result, runtime)
        @test_throws "global numerical value `LIMIT` must remain a runtime HAVE input" cpp_source(
            Refused.varying_global; want = :result, runtime)
        @test_throws "which only one name may hold" cpp_source(Refused.second_name; want = :result, runtime)
        @test_throws "a key of type `Int64` for a `Dict{Float64, Float64}`" cpp_source(
            Refused.other_key; want = :result, runtime)
    end
    @test_throws "tuples containing arrays" cpp_source(destructured; want = :result, runtime = :exceptions)
    @test_throws "is an error message only, so it cannot be a key or value of a `Dict{String, Int64}`" cpp_source(
        Refused.message_key; want = :result, runtime = :portable)
    @test_throws "is translated by the portable runtime" cpp_source(vector_message; want = :result,
                                                                   runtime = :exceptions)

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for (runtime, forms) in ((:portable, [BOTH; PORTABLE]), (:exceptions, [BOTH; EXCEPTIONS]))
        portable = runtime === :portable
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in forms]
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in forms)...)
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-Werror"] : String[]) do symbol
            @testset "$name" for (name, spec) in forms
                native, fn = prepare(spec; want = :result), symbol(portable ? name : Symbol(:checked_, name))
                for (x, n, k) in CASES
                    expected = try native(copy(x), n, copy(k)) catch err; err end
                    status, value = entry(fn, x, n, k)
                    same = expected isa Exception ? status == status_of(expected) : status == 0 && isequal(value, expected)
                    same || @info "C++ and native differ" runtime name x n k expected status value
                    @test same
                end
            end
        end
    end

    @testset "string-keyed partition (portable inputs)" begin
        partition = cpp_entry(label_rows; want = :positions, name = :label_rows)
        native = prepare(label_rows; want = :positions)
        labels = ["z", "", "a\0b", "é", "a", "e\u0301", "α", "a\0", "😀"]
        many = ["cell-$j" for j in 41:-1:1]   # grows the table past its first 16 slots
        cases = [(labels, [labels; "b"; "a"; ""; "a\0b\0"]), (String[], ["a"]), (["a"], String[]),
                 (many, [many[mod1(7j, 41)] for j in 1:60]), (["a", "b", "a"], ["a"]), (["", ""], [""])]
        compiled([partition.source]; flags = ["-fno-exceptions", "-Wall", "-Werror"]) do symbol
            fn = symbol(:label_rows)
            for (cells, rows) in cases
                expected = try native(cells, rows) catch err; err end
                a, b = [collect(codeunits(s)) for s in cells], [collect(codeunits(s)) for s in rows]
                ra, rb = record.(a), record.(b)
                out = fill(Int64(-99), length(cells) + length(rows) + 1)
                result = Ref((pointer(out), Int64(length(out)), Int64(-1)))
                status = GC.@preserve a b ra rb out ccall(fn, Cint,
                    (Ref{Tuple{Labels,Labels}}, Ref{Tuple{Ptr{Int64},Int64,Int64}}), (record(ra), record(rb)), result)
                if expected isa Exception
                    @test expected isa ArgumentError && status == 1
                else
                    @test status == 0 && out[1:result[][3]] == expected
                end
            end
        end
    end
end

end
