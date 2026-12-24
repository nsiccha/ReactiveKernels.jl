module TestJSCustomStructs
using ReactiveKernels, Test
import ReactiveKernelsJS

struct ShiftedColumn <: AbstractMatrix{Float64}
    values::Vector{Float64}
    shift::Float64
end
Base.size(A::ShiftedColumn) = (length(A.values), 1)
function Base.getindex(A::ShiftedColumn, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    A.values[i] + A.shift
end
read_column(A::ShiftedColumn) = [A[i, 1] for i in 1:size(A, 1)]
make_column(values, shift) = ShiftedColumn(values, shift)
@kernel custom_matrix(values, shift) = begin
    A = make_column(values, shift)
    y = read_column(A)
    return y
end
@kernel custom_output(values, shift) = begin
    A = make_column(values, shift)
    return A
end
const prepared_column = prepare(custom_output; have = (:values, :shift), want = :A)
read_prepared(values, shift) = read_column(prepared_column(values, shift))
@kernel custom_prepared(values, shift) = begin
    y = read_prepared(values, shift)
    return y
end
@kernel custom_bound(A) = begin
    y = read_column(A)
    return y, A
end
@kernel custom_entry(values, shift, i, j, active) = begin
    A = make_column(values, shift)
    y = active ? A[i, j] : shift
    return y
end
column_bounds(values, i, k) = checkbounds(Bool, ShiftedColumn(values, 0.0), i, 1, k)
@kernel custom_bounds(values, i, k) = begin
    valid = column_bounds(values, i, k)
    return valid
end
column_loss(values) = sum(abs2, read_column(ShiftedColumn(values, 2.0)))
@kernel custom_loss(values) = begin
    y = column_loss(values)
    return y
end

struct TypedColumn{T} <: AbstractMatrix{T}
    values::Vector{T}
end
Base.size(A::TypedColumn) = (length(A.values), 1)
function Base.getindex(A::TypedColumn, i::Int, j::Int)
    checkbounds(A, i, j)
    A.values[i]
end
@kernel typed_column(values) = begin
    A = TypedColumn(values)
    return A
end

struct CheckedScale{V}
    values::V
    scale::Float64
    function CheckedScale(values::V, scale::Float64) where V
        scale > 0 || throw(ArgumentError("scale must be positive"))
        new{V}(values, scale)
    end
end
struct Envelope{T}
    payload::T
end
struct RaggedColumns <: AbstractMatrix{Float64}
    columns::Vector{Vector{Float64}}
    nrows::Int
end
Base.size(A::RaggedColumns) = (A.nrows, length(A.columns))
function Base.getindex(A::RaggedColumns, i::Int, j::Int)
    checkbounds(A, i, j)
    col = A.columns[j]
    i <= length(col) ? col[i] : 0.0
end
function Base.:*(A::RaggedColumns, x::Vector{Float64})
    length(x) == size(A, 2) || throw(DimensionMismatch("coefficient count"))
    result = zeros(size(A, 1))
    Base.require_one_based_indexing(result, x)
    for j in axes(A, 2), i in axes(A, 1)
        result[i] += A[i, j] * x[j]
    end
    result
end
@kernel custom_ragged(columns, nrows, coefficients) = begin
    A = RaggedColumns(columns, nrows)
    y = A * coefficients
    return A, y
end
function Base.getproperty(x::CheckedScale, key::Symbol)
    key === :total && return sum(getfield(x, :values)) * getfield(x, :scale)
    getfield(x, key)
end
function records(values, scale)
    owned = copy(values)
    a = Envelope(CheckedScale(owned, scale))
    b = a.payload
    before = b.total
    for i in eachindex(owned)
        owned[i] += 1
    end
    (before, a.payload.total, b.values === owned)
end
@kernel custom_records(values, scale) = begin
    result = records(values, scale)
    return result
end

@testset "JavaScript authored immutable records and read-only matrix methods" begin
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
        cases = [(collect(1.0:n), shift) for n in (0, 1, 7, 37) for shift in (-2.0, 0.0, 4.5)]
        native = prepare(custom_matrix; have = (:values, :shift), want = :y)
        source = ReactiveKernels.js_source(custom_matrix; have = (:values, :shift), want = :y,
            types = (; values = Vector{Float64}, shift = Float64), name = :column)
        @test occursin(r"while \(|for \(", source)
        for vectors in (:array, :float64array)
            for (c, r) in zip(cases, ReactiveKernels.js_run(source, :column, cases; vectors))
                @test r.error === nothing
                @test r.value == native(c...)
                @test !r.inputs_mutated
            end
        end
        nested_source = ReactiveKernels.js_source(custom_prepared;
            have = (:values, :shift), want = :y,
            types = (; values = Vector{Float64}, shift = Float64), name = :nested)
        for (c, r) in zip(cases, ReactiveKernels.js_run(nested_source, :nested, cases))
            @test r.error === nothing
            @test r.value == native(c...)
            @test !r.inputs_mutated
        end
        entries = [(v, 3.0, i, j, active) for v in (Float64[], [1.0, 2.0])
            for i in (0, 1, 2, 3) for j in (0, 1, 2) for active in (false, true)]
        entry_native = prepare(custom_entry; have = (:values, :shift, :i, :j, :active), want = :y)
        entry_source = ReactiveKernels.js_source(custom_entry;
            have = (:values, :shift, :i, :j, :active), want = :y,
            types = (; values = Vector{Float64}, shift = Float64, i = Int, j = Int, active = Bool), name = :entry)
        for (c, r) in zip(entries, ReactiveKernels.js_run(entry_source, :entry, entries))
            expected = try entry_native(c...) catch e; e end
            @test !r.inputs_mutated
            if expected isa Exception
                @test r.julia_error && r.error == string(nameof(typeof(expected)))
            else
                @test r.error === nothing
                @test r.value == expected
            end
        end
        # The first axis follows the input length. Beyond the matrix rank
        # Julia supplies a singleton axis, even when the axes tuple is empty.
        bounds_source = ReactiveKernels.js_source(custom_bounds;
            have = (:values, :i, :k), want = :valid,
            types = (; values = Vector{Float64}, i = Int, k = Int), name = :bounds)
        bounds_cases = [(zeros(n), i, k) for n in (0, 1, 4) for i in (0, 1, 4, 5) for k in (0, 1, 2)]
        for (c, r) in zip(bounds_cases, ReactiveKernels.js_run(bounds_source, :bounds, bounds_cases))
            @test r.error === nothing
            @test r.value === column_bounds(c...)
        end
        record_cases = [(collect(1.0:n), scale) for n in (0, 1, 9, 41) for scale in (-1.0, 0.0, 2.0)]
        record_source = ReactiveKernels.js_source(custom_records; have = (:values, :scale), want = :result,
            types = (; values = Vector{Float64}, scale = Float64), name = :records)
        for (c, r) in zip(record_cases, ReactiveKernels.js_run(record_source, :records, record_cases))
            expected = try records(c...) catch e; e end
            @test !r.inputs_mutated
            if expected isa Exception
                @test r.julia_error && r.error == "ArgumentError"
                @test r.message in (expected.msg, sprint(showerror, expected))
            else
                @test r.error === nothing
                @test Tuple(r.value) == expected
            end
        end
        output_source = ReactiveKernels.js_source(custom_output;
            have = (:values, :shift), want = :A,
            types = (; values = Vector{Float64}, shift = Float64), name = :matrix)
        for (c, r) in zip(cases, ReactiveKernels.js_run(output_source, :matrix, cases))
            @test r.error === nothing
            @test r.value == Matrix(ShiftedColumn(c...))
            @test size(r.value) == (length(c[1]), 1)
            @test !r.inputs_mutated
        end
        bound_bodies = String[]
        for n in (0, 3, 300)
            A = ShiftedColumn(collect(1.0:n), 1.5 + n)
            bound = prepare(custom_bound; have = (:A,), want = (:y, :A), bound = (; A))
            source = ReactiveKernels.js_source(bound; name = :bound)
            push!(bound_bodies, join(filter(l -> !startswith(l, "const _rk_bound_"), split(source, '\n')), '\n'))
            r = only(ReactiveKernels.js_run(source, :bound, [()]))
            @test r.error === nothing
            @test r.value[1] == read_column(A)
            @test r.value[2] == Matrix(A)
        end
        @test all(==(first(bound_bodies)), bound_bodies)
        ragged_cases = [(Vector{Float64}[], 0, Float64[]),
                        (Vector{Float64}[], 4, Float64[]),
                        ([Float64[], [2.0]], 4, [3.0, 4.0]),
                        ([[1.0, 3.0], Float64[], [2.0]], 3, [0.5, 2.0, 3.0]),
                        ([[1.0]], 2, Float64[])]
        ragged_native = prepare(custom_ragged; have = (:columns, :nrows, :coefficients), want = (:A, :y))
        ragged_source = ReactiveKernels.js_source(custom_ragged;
            have = (:columns, :nrows, :coefficients), want = (:A, :y),
            types = (; columns = Vector{Vector{Float64}}, nrows = Int, coefficients = Vector{Float64}), name = :ragged)
        for vectors in (:array, :float64array)
            for (c, r) in zip(ragged_cases, ReactiveKernels.js_run(ragged_source, :ragged, ragged_cases; vectors))
                expected = try ragged_native(c...) catch e; e end
                @test !r.inputs_mutated
                if expected isa Exception
                    @test r.julia_error && r.error == "DimensionMismatch"
                    @test r.message in (expected.msg, sprint(showerror, expected))
                else
                    @test r.error === nothing
                    @test r.value[1] == Matrix(expected[1])
                    @test r.value[2] == expected[2]
                end
            end
        end
        for T in (Int64, Bool)
            source = ReactiveKernels.js_source(typed_column; have = (:values,), want = :A,
                types = (; values = Vector{T}), name = :typed)
            typed_cases = [(T[],), (T[0, 1],)]
            for (c, r) in zip(typed_cases, ReactiveKernels.js_run(source, :typed, typed_cases))
                @test r.error === nothing
                @test r.value isa Matrix{T}
                @test r.value == Matrix(TypedColumn(c[1]))
            end
        end
    end
end

using Enzyme
@testset "Ordinary reverse through authored custom matrices" begin
    loss = prepare(custom_loss; have = (:values,), want = :y)
    for n in (0, 1, 13)
        x = sin.(Float64.(1:n))
        reference_dx, native_dx = zero(x), zero(x)
        Enzyme.autodiff(Enzyme.Reverse, column_loss, Enzyme.Active,
            Enzyme.Duplicated(x, reference_dx))
        Enzyme.autodiff(Enzyme.Reverse, loss, Enzyme.Active,
            Enzyme.Duplicated(x, native_dx))
        @test loss(x) == column_loss(x)
        @test native_dx == reference_dx == 2 .* (x .+ 2)
    end
end
end
