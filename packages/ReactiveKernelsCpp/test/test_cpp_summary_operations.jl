module CppSummaryOperationsTests

# Operations of summary helpers that `cpp_source` refused until 0.2.114:
# `repeat(x; inner, outer)`, comprehensions with nested `for` clauses or a
# filter, integer `fld`, `cld`, `mod` and `mod1`, Statistics' `median`,
# `map(f, x)`, `getfield` with a field named in the call, `Tuple` of a
# generator over a tuple whose length its type gives, and gathers of vectors
# of records. Each emitted kernel is compiled and compared with the native
# `prepare` of the same kernel, its errors with Julia's.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl, Statistics
using ReactiveKernels: cpp_source, cpp_entry, CppEmissionError

# Every kernel takes a vector `x` of numbers, `n` and positions `k`, and gives
# a vector of numbers.
const BOTH = Pair{Symbol,Any}[]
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
const Row = @NamedTuple{a::Float64, b::Float64}
@traceable rows_of(x) = [(a = x[i], b = 2.0 * x[i] - 1.0) for i in 1:length(x)]
@traceable pairs_of(x) = [(x[i], i) for i in 1:length(x)]
@traceable flat(M) = vcat(size(M, 1), size(M, 2), [1.0 * M[i] for i in 1:length(M)])

# `repeat` with inner and outer counts, which may come from the data.
@form BOTH repeat_inner 1.0 .* repeat(k; inner = n)
@form BOTH repeat_outer repeat(x; outer = n)
@form BOTH repeat_both repeat(x; inner = n, outer = 2)
@form BOTH repeat_counted repeat(x; outer = length(k), inner = 2)
@form BOTH repeat_range 1.0 .* repeat(1:n; inner = 2, outer = length(k))
@form BOTH repeat_negative repeat(x; inner = length(k) - 1, outer = n - 2)

# Comprehensions whose length the data decide.
@form BOTH nested 1.0 .* [i for i in eachindex(x) for _ in k]
@form BOTH nested_reading [x[j] for i in 1:n for j in 1:i]
@form BOTH nested_three [1.0 * (i + j + l) for i in 1:n for j in 1:i for l in k]
@form BOTH nested_filtered [x[i] * j for i in eachindex(x) if x[i] > 0 for j in k if j != 1]
@form BOTH filtered [v for v in x if v > 0.5]
@form BOTH filtered_typed Float64[i for i in k if isodd(i)]
@form BOTH filtered_none [v for v in x if v > 100.0]
@form BOTH nested_out_of_bounds [x[i + 1] for i in eachindex(x) for _ in k]
# A name the element assigns that the function already has is the
# function's, as Julia's comprehension closure assigns it; a new one is each
# element's own.
@form BOTH nested_local begin
    t = 5.0
    v = [(t = x[i] * j; t + 1.0) for i in eachindex(x) for j in 1:2]
    vcat(v, t)
end
@form BOTH nested_fresh [(u = x[i] * j; u + 1.0) for i in eachindex(x) for j in 1:2 if x[i] > 0]
@form BOTH single_local begin
    t = 5.0
    v = [(t = 2.0 * w; t + 1.0) for w in x]
    vcat(v, t)
end

# Integer rounding division and modulus, with Julia's signs and errors.
@form BOTH floored 1.0 .* vcat([fld(a, n) for a in k], [fld(n, a) for a in k])
@form BOTH ceiled 1.0 .* vcat([cld(a, n) for a in k], [cld(n, a) for a in k])
@form BOTH modulus 1.0 .* vcat([mod(a, n) for a in k], [mod(n, a) for a in k])
@form BOTH modulus_one 1.0 .* vcat([mod1(a, n) for a in k], [mod1(-n, a) for a in k])
@form BOTH flat_cells 1.0 .* [cld(j, length(k)) for j in 1:(n * length(k))]
@form BOTH flat_levels [x[mod1(j, length(x))] for j in 1:(n * length(x))]
@form BOTH extreme_modulus begin
    least = -9223372036854775807 - 1
    1.0 .* [mod(least, a) + mod1(least, a) for a in k]
end
@form BOTH extreme_floored begin
    least = -9223372036854775807 - 1
    1.0 .* [fld(least, a) for a in k]
end
@form BOTH narrow 1.0 .* [mod1(Int32(a), Int32(n)) + cld(Int32(a), Int32(2)) for a in k]
@form BOTH unsigned_operands 1.0 .* [cld(UInt64(abs(a)), UInt64(n)) + mod(UInt64(abs(a)), UInt64(3)) for a in k]
@form BOTH mod_type 1.0 .* [mod(a, UInt32) for a in k]

# Statistics' median: a NaN gives NaN, the order puts -0.0 before 0.0, an
# even count takes the middle of two, and no entries is an ArgumentError.
@form BOTH median_of [median(x)]
@form BOTH median_gathered [median(x[k])]
@form BOTH median_integers [median(k)]
@form BOTH median_matrix [median(reshape(x, n, 2))]
@form BOTH median_nan [median(vcat(x, 0.0 / 0.0))]
@form BOTH median_zeros [median(vcat(x .* 0.0, -0.0)), median(vcat(-0.0, 0.0, -0.0)), median([0.0, -0.0])]
@form BOTH median_narrow [1.0 * median(Float32.(x))]
@form BOTH median_rows [median([r.a for r in rows_of(x)]), median([r.b for r in rows_of(x)])]

# `map` of one collection.
@form BOTH mapped map(t -> isnan(t) ? Inf : 2.0 * t, x)
@form BOTH mapped_capture 1.0 .* map(i -> i + n, k)
@form BOTH mapped_function map(abs, x)
@form BOTH mapped_range 1.0 .* map(i -> i * 2, 1:n)
@form BOTH mapped_matrix flat(map(t -> t^2, reshape(x, n, 2)))
@form BOTH mapped_sum [sum(map(t -> isnan(t) ? Inf : Float64(t), x))]

# `getfield` and `getproperty` with the field written in the call.
@form BOTH field_broadcast getfield.(rows_of(x), :a)
@form BOTH field_called [getfield(r, :b) + getproperty(r, :a) for r in rows_of(x)]
@form BOTH field_position [1.0 * getfield(t, 2) + getfield(t, 1) for t in pairs_of(x)]

# `Tuple` of a generator over a tuple, translated once per entry.
@form BOTH tuple_of_fields begin
    t = Tuple(median(getfield.(rows_of(x), q)) for q in fieldnames(Row))
    [t[1], t[2]]
end
@form BOTH tuple_of_values begin
    t = Tuple(2.0 * v for v in (x[1], n))
    [t[1], t[2]]
end
# `sum` and `prod` of a tuple of one number type, folded as Julia folds it.
@form BOTH tuple_folded begin
    t = Tuple(median(getfield.(rows_of(x), q)) for q in fieldnames(Row))
    [sum(t), prod(t), sum((x[1], x[2], x[3])), 1.0 * sum((Int32(n), Int32(2))), 1.0 * prod((n, n, 3))]
end

# Gathers of records, at positions and at a mask.
@form BOTH rows_at getfield.(rows_of(x)[k], :a)
@form BOTH rows_at_fields [r.b for r in rows_of(x)[k]]
@form BOTH rows_masked [r.a + r.b for r in rows_of(x)[x .> 0.5]]
@form BOTH tuples_at [1.0 * t[2] for t in pairs_of(x)[k]]
@form BOTH rows_in_helper [sum([r.a for r in rows_of(x)[k]])]
# A sum over a tuple of a Float64 and an Int64, refused until 0.2.133.
@form BOTH tuple_mixed_sum [sum((x[1], n))]

# A sum over several indices. Julia evaluates every range before an index
# exists, so `n` in the range of `j` is the argument, and it runs the first
# index fastest, which decides the last digits. C++ did neither before 0.2.289,
# and refused a condition on more than one index.
@form BOTH sum_order [sum(x[i] / (i + 3j) for i in eachindex(x), j in 1:4; init = 0.0)]
@form BOTH sum_outer_name [sum(1.0 * n * j for n in 1:3, j in 1:n; init = 0.0)]
@form BOTH sum_unseeded [isempty(x) || isempty(k) ? 0.0 : sum(x[i] / j for i in eachindex(x), j in k if j < 9)]
@form BOTH sum_pairs [sum(x[i] * x[j] / 3 for i in eachindex(x), j in eachindex(x) if i < j; init = 0.0)]
@form BOTH sum_triples [sum(x[i] / j + l for i in eachindex(x), j in 1:n, l in k if i + j > l; init = 0.5)]
@form BOTH sum_computed [sum(u - w / 3 for u in 2 .* x, w in 0.5 .+ k if u * w > 0; init = 0.0)]
@form BOTH sum_inner_arrays [sum(sum(x .* j) - i for i in 1:n, j in k if sum(x) > i - j; init = 0.0)]
@form BOTH sum_out_of_bounds [sum(x[i + j] for i in eachindex(x), j in k if i > j; init = 0.0)]

const REFUSED = Pair{Symbol,Any}[]
@form REFUSED repeat_tuple repeat(x; inner = (2,))
@form REFUSED repeat_other repeat(x; inner = 2, dims = 1)
@form REFUSED nested_rows [x[1:i] for i in k for _ in 1:2]
@form REFUSED filtered_pairs [x[i] * j for i in 1:n, j in k if i > j]
@form REFUSED sum_destructured [sum(a * b for (a, b) in zip(x, k); init = 0.0)]
@form REFUSED tuple_over_vector Tuple(v for v in x)
@form REFUSED mapped_runtime_count map(+, x, x)
@form REFUSED float_modulus [mod(v, 2.0) for v in x]
@form REFUSED field_unknown [getfield(r, ifelse(n > 1, :a, :b)) for r in rows_of(x)]
# A gather at positions of a vector of vectors the body builds: the portable
# runtime translates it since 0.2.120, its result holding the same inner
# vectors as Julia's (test_cpp_nested_gathers.jl). The exception runtime's
# `std::vector` elements would copy them, so it still refuses the nested local.
const PORTABLE_ONLY = Pair{Symbol,Any}[]
@form PORTABLE_ONLY vectors_at [x[1:i] for i in 1:n][k]

const X = [-1.25, 0.25, 0.75, 2.0, 1.0, -0.5]
const CASES = [(X, 3, [3, 1, 1]), (X, 3, [2, 1]), (X, 3, Int64[]), (X, 3, [4]), (X, 3, [1, 0]), (X, 3, [-1]),
               (X, 3, [7]), (X, 3, [1, 2, 3, 1, 2, 3]), (X, 3, [-7, -3, 5, 6]), ([1.0, 2.0], 1, [1]),
               ([1.0, 2.0], 1, [2, 1]), ([1.0, NaN, -0.0], 1, [-4, 3]), (Float64[], 0, Int64[]),
               (Float64[], 0, [1]), ([0.0, -0.0, 0.0], 2, [-1, -2])]

# The output plate of a summary: one cell per group, each reading the records
# at its group's positions.
@kernel group_rows(x::Vector{Float64}, groups::Vector{Vector{Int64}}) = begin
    out = plate(eachindex(groups)) do o
        cell::Float64 = sum([r.a for r in rows_of(x)[groups[o]]]) + median([r.b for r in rows_of(x)[groups[o]]])
    end
end

# Summary helpers called from kernels whose inputs are records: each
# translates, and the C++ compiles.
@traceable repeated_positions(f, l) = repeat(collect(eachindex(f)); inner = length(l))
@traceable nested_positions(f, l) = [k for k in eachindex(f) for _ in l]
@traceable cycled_values(f, l) = [Float64(l[mod1(j, length(l))]) for j in 1:length(f) * length(l)]
@traceable median_mapped(x) = median(map(t -> isnan(t) ? Inf : Float64(t), x))
@traceable median_pair(entries) = (a = median(getfield.(entries, :a)), b = median([c.b for c in entries]))
@traceable median_fields_sum(entries) = sum(Tuple(median(getfield.(entries, q)) for q in fieldnames(Row)))
@kernel k_repeated_positions(f::Vector{Int}, l::Vector{Float64}) = begin y::Vector{Int} = repeated_positions(f, l) end
@kernel k_nested_positions(f::Vector{Int}, l::Vector{Float64}) = begin y::Vector{Int} = nested_positions(f, l) end
@kernel k_cycled_values(f::Vector{Int}, l::Vector{Float64}) = begin y::Vector{Float64} = cycled_values(f, l) end
@kernel k_median_mapped(x::Vector{Float64}) = begin y::Float64 = median_mapped(x) end
@kernel k_median_pair(entries::Vector{Row}) = begin y::Row = median_pair(entries) end
@kernel k_median_fields_sum(entries::Vector{Row}) = begin y::Float64 = median_fields_sum(entries) end
@kernel k_grouped_pairs(entries::Vector{Row}, groups::Vector{Vector{Int}}) = begin
    y = plate(eachindex(groups)) do o
        pair::Row = median_pair(entries[groups[o]])
    end
end

status_of(::Union{DimensionMismatch,ArgumentError}) = 1
status_of(::BoundsError) = 3
status_of(::DivideError) = 4
status_of(::InexactError) = 7
status_of(err) = throw(err)

const CHECKED = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::domain_error&) { return 4; }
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

function entry(fn, x, n, k)
    out, len = fill(-99.0, 256), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), n, k, length(k), out, 256, len)
    status, status == 0 ? out[1:len[]] : nothing
end

struct VectorIn{T}; data::Ptr{T}; length::Int64; end
# A nested result: the inner vectors' descriptors, then their packed values.
struct NestedOut
    data::Ptr{VectorIn{Float64}}; capacity::Int64; length::Int64
    values::Ptr{Float64}; values_capacity::Int64; values_length::Int64
end
struct VectorOut{T}; data::Ptr{T}; capacity::Int64; length::Int64; end

@testset "C++ summary operations" begin
    for (name, spec) in REFUSED, runtime in (:portable, :exceptions)
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime)
    end
    @test_throws r"a sum over a destructured index" cpp_source(sum_destructured; want = :result)
    for (name, spec) in PORTABLE_ONLY
        @test_throws CppEmissionError cpp_source(spec; want = :result, name, runtime = :exceptions)
    end

    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end

    @testset "values and errors ($runtime)" for runtime in (:portable, :exceptions)
        portable = runtime === :portable
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in BOTH]
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in BOTH)...)
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-Werror"] : String[]) do symbol
            @testset "$name" for (name, spec) in BOTH
                native, fn = prepare(spec; want = :result), symbol(portable ? name : Symbol(:checked_, name))
                for (x, n, k) in CASES
                    expected = try native(copy(x), n, k) catch err; err end
                    status, value = entry(fn, x, n, k)
                    same = expected isa Exception ? status == status_of(expected) : status == 0 && isequal(value, expected)
                    same || @info "C++ and native differ" runtime name x n k expected status value
                    @test same
                end
            end
        end
    end

    @testset "a gathered vector of vectors (portable)" begin
        sources = [cpp_source(spec; want = :result, name, runtime = :portable) for (name, spec) in PORTABLE_ONLY]
        compiled(sources; flags = ["-fno-exceptions", "-Wall", "-Werror"]) do symbol
            @testset "$name" for (name, spec) in PORTABLE_ONLY
                native, fn = prepare(spec; want = :result), symbol(name)
                for (x, n, k) in CASES
                    expected = try native(copy(x), n, k) catch err; err end
                    input = Ref((VectorIn(pointer(x), length(x)), n, VectorIn(pointer(k), length(k))))
                    # The first call reports the lengths, the second fills the buffers.
                    query = Ref(NestedOut(C_NULL, 0, 0, C_NULL, 0, 0))
                    status = GC.@preserve x k ccall(fn, Cint, (Ptr{Cvoid}, Ref{NestedOut}), input, query)
                    value = nothing
                    if status == 0
                        table = Vector{VectorIn{Float64}}(undef, query[].length)
                        values = Vector{Float64}(undef, query[].values_length)
                        out = Ref(NestedOut(pointer(table), length(table), 0, pointer(values), length(values), 0))
                        status = GC.@preserve x k table values ccall(fn, Cint, (Ptr{Cvoid}, Ref{NestedOut}), input, out)
                        if status == 0
                            value = GC.@preserve table values [copy(unsafe_wrap(Array, e.data, e.length)) for e in table]
                        end
                    end
                    same = expected isa Exception ? status == status_of(expected) :
                        status == 0 && length(value) == length(expected) && all(map(isequal, value, expected))
                    same || @info "C++ and native differ" name x n k expected status value
                    @test same
                end
            end
        end
    end

    @testset "records gathered in plate cells" begin
        source = cpp_source(group_rows; want = :out, name = :group_rows, runtime = :portable)
        compiled([source]; flags = ["-fno-exceptions", "-Wall", "-Werror"]) do symbol
            native = prepare(group_rows; want = :out)
            for (x, groups) in ((X, [[1, 2], [3], [6, 1, 1]]), (X, [Int64[]]), (X, [[2], [7]]), (X, Vector{Int64}[]))
                expected = try native(x, groups) catch err; err end
                buffer = fill(NaN, 64)
                descriptors = [VectorIn(pointer(g), length(g)) for g in groups]
                GC.@preserve x groups descriptors buffer begin
                    out = Ref((VectorOut(pointer(buffer), 64, -1),))
                    status = ccall(symbol(:group_rows), Cint, (Ptr{Cvoid}, Ptr{Cvoid}),
                                   Ref((VectorIn(pointer(x), length(x)), VectorIn(pointer(descriptors), length(groups)))), out)
                    if expected isa Exception
                        @test status == status_of(expected)
                    else
                        @test status == 0 && isequal(buffer[1:out[][1].length], expected)
                    end
                end
            end
        end
    end

    @testset "summary helpers" begin
        V, I, VN = Vector{Float64}, Vector{Int}, Vector{Row}
        generated = [name => cpp_entry(k; types, name) for (name, k, types) in
                     ((:k_repeated_positions, k_repeated_positions, (I, V)),
                      (:k_nested_positions, k_nested_positions, (I, V)),
                      (:k_cycled_values, k_cycled_values, (I, V)), (:k_median_mapped, k_median_mapped, (V,)),
                      (:k_median_pair, k_median_pair, (VN,)), (:k_median_fields_sum, k_median_fields_sum, (VN,)),
                      (:k_grouped_pairs, k_grouped_pairs, (VN, Vector{Vector{Int}})))]
        for (name, e) in generated
            mktempdir() do dir
                file = joinpath(dir, "entry.cpp")
                write(file, e.source)
                output = IOBuffer()
                checked = success(pipeline(`$(Sys.which("c++")) -std=c++17 -fsyntax-only -fno-exceptions -Wall -Werror $file`;
                                           stdout = output, stderr = output))
                checked || @info "the C++ compiler refused an entry" name String(take!(output))
                @test checked
            end
        end
    end
end

end
