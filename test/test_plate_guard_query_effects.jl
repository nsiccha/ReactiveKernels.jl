module PlateGuardQueryEffectsTests
using ReactiveKernels, Test
const RK = ReactiveKernels

struct QueryVector <: AbstractVector{Float64}
    values::Vector{Float64}
    queries::Base.RefValue{Int}
    throwing::Bool
end
Base.size(x::QueryVector) = size(x.values)
Base.axes(x::QueryVector) = axes(x.values)
Base.IndexStyle(::Type{QueryVector}) = IndexLinear()
Base.getindex(x::QueryVector, i::Int) = x.values[i]
Base.broadcastable(x::QueryVector) = x
Base.similar(x::QueryVector, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)
function Base.eltype(x::QueryVector)
    x.queries[] += 1
    x.throwing && error("observable eltype query")
    Float64
end
noop_shape(x) = nothing
@kernel first_float(x::Float64, unused::Float64) = x
@kernel first_reference(x::Float64, unused::Float64) = x
RK.input_check!(first_reference, :x, noop_shape, :x)
@kernel add_float(x::Float64, y::Float64) = x + y
@kernel add_reference(x::Float64, y::Float64) = x + y
RK.input_check!(add_reference, :x, noop_shape, :x)
@kernel unused_rows(xs, ys) = begin
    result = plate(xs, ys) do x, y
        first_float(x, y)
    end
    return result
end
@kernel unused_reference_rows(xs, ys) = begin
    result = plate(xs, ys) do x, y
        first_reference(x, y)
    end
    return result
end
@kernel used_rows(xs, ys) = begin
    result = plate(xs, ys) do x, y
        add_float(x, y)
    end
    return result
end
@kernel used_reference_rows(xs, ys) = begin
    result = plate(xs, ys) do x, y
        add_reference(x, y)
    end
    return result
end
native_first(x::Float64, unused::Float64) = x
native_add(x::Float64, y::Float64) = x + y
capture(f) = try (:value, f()) catch err; (:error, typeof(err), sprint(showerror, err)) end

struct ReplacementVector <: AbstractVector{Float64}
    replacement::Vector{Int}
end
Base.size(x::ReplacementVector) = size(x.replacement)
Base.getindex(x::ReplacementVector, i::Int) = Float64(x.replacement[i])
Base.broadcastable(x::ReplacementVector) = x.replacement
@kernel constant_float(x::Float64) = 1.0
@kernel replaced_rows(xs::ReplacementVector) = begin
    result = plate(xs) do x
        constant_float(x)
    end
    return result
end
native_constant_float(x::Float64) = 1.0

struct CustomElement end
# Legal extension on an owned element type: actual reads need not equal the
# Array's element metadata. Optimization evidence must therefore decline it.
Base.getindex(x::Vector{CustomElement}, i::Int) = (checkbounds(x, i); 1)
@kernel constant_custom(x::CustomElement) = 1.0
@kernel custom_storage_rows(xs::Vector{CustomElement}) = begin
    result = plate(xs) do x
        constant_custom(x)
    end
    return result
end
native_constant_custom(x::CustomElement) = 1.0

struct ObservedElement end
struct ThrowingElement end
const storage_reads = Ref(0)
function Base.getindex(x::Vector{ObservedElement}, i::Int)
    checkbounds(x, i)
    storage_reads[] += 1
    ObservedElement()
end
function Base.getindex(x::Vector{ThrowingElement}, i::Int)
    checkbounds(x, i)
    storage_reads[] += 1
    error("observable storage read")
end
@kernel constant_observed(x::ObservedElement) = 1.0
@kernel constant_throwing(x::ThrowingElement) = 1.0
@kernel observed_storage_rows(xs::Vector{ObservedElement}) = begin
    result = plate(xs) do x
        constant_observed(x)
    end
    return result
end
@kernel throwing_storage_rows(xs::Vector{ThrowingElement}) = begin
    result = plate(xs) do x
        constant_throwing(x)
    end
    return result
end
native_constant_observed(x::ObservedElement) = 1.0
native_constant_throwing(x::ThrowingElement) = 1.0

@kernel constant_ragged(x::Vector{Bool}) = 1.0
@kernel unused_ragged_rows(xs::Vector{Vector{Bool}}) = begin
    result = plate(xs) do x
        constant_ragged(x)
    end
    return result
end
native_constant_ragged(x::Vector{Bool}) = 1.0

@testset "type guards add no observable container type queries" begin
    @test RK._plate_guard_argument_type(Vector{Float64}) === Float64
    @test RK._plate_guard_argument_type(Base.RefValue{Float64}) === Float64
    @test RK._plate_guard_argument_type(Tuple{Float64,Float64}) === Float64
    @test RK._plate_guard_argument_type(Float64) === Float64
    @test RK._plate_guard_argument_type(QueryVector) === Any
    @test RK._plate_guard_argument_type(ReplacementVector) === Any
    @test RK._plate_guard_argument_type(Vector{CustomElement}) === Any
    @test RK._plate_guard_argument_type(Base.RefValue{CustomElement}) === Any
    @test RK._plate_guard_argument_type(Tuple{CustomElement}) === Any
    @test RK._plate_guard_argument_type(QueryVector, true) === QueryVector
    # A view of an `Array`, and a view of such a view, is the array's storage:
    # its cells are read from the type parameters like the array's own. A view
    # of anything else is not read.
    storage = collect(1.0:12.0)
    block = view(storage, 3:10)
    gathered = view(block, [1, 3, 3, 8])
    @test RK._plate_guard_argument_type(typeof(block)) === Float64
    @test RK._plate_guard_argument_type(typeof(gathered)) === Float64
    @test RK._plate_guard_argument_type(typeof(view([1, 2, 3], 1:2))) === Int
    @test RK._plate_guard_argument_type(typeof(view(reshape(storage, 3, 4), :, 2))) === Float64
    @test RK._plate_guard_argument_type(typeof(view(1:5, [1, 2]))) === Any
    @test RK._plate_guard_argument_type(typeof(view(Any[1.0, 2.0], 1:2))) === Any
    @test RK._plate_guard_argument_type(typeof(view(CustomElement[], 1:0))) === Any
    @test RK._plate_guard_argument_type(
        typeof(view(QueryVector(storage, Ref(0), false), 1:2))) === Any
    @test RK._plate_guard_argument_type(SubArray) === Any
    @test RK._plate_guard_argument_type(typeof(gathered), true) === typeof(gathered)
    for (spec, reference_spec, native) in (
            (unused_rows, unused_reference_rows, native_first),
            (used_rows, used_reference_rows, native_add))
        k, reference = prepare(spec), prepare(reference_spec)
        for n in (0, 3), throwing in (false, true)
            xs = collect(1.0:n)
            values = collect(2.0:n+1)
            count, refcount = Ref(0), Ref(0)
            v = QueryVector(values, count, throwing)
            control = QueryVector(values, refcount, throwing)
            actual = capture(() -> k(xs, v))
            original = capture(() -> reference(xs, control))
            @test actual == original
            @test count[] == refcount[]
            if !throwing
                @test actual == (:value, native.(xs, values))
            elseif n == 0 && spec === unused_rows
                @test actual == (:value, Float64[])
                @test count[] == 0
            end
        end
    end
    replacement = prepare(replaced_rows)
    for n in (0, 3)
        v = ReplacementVector(collect(1:n))
        if n == 0
            @test isempty(replacement(v))
            @test isempty(native_constant_float.(v))
        else
            @test_throws MethodError replacement(v)
            @test_throws MethodError native_constant_float.(v)
        end
    end
    custom = prepare(custom_storage_rows)
    @test isempty(custom(CustomElement[]))
    @test_throws MethodError custom(fill(CustomElement(), 3))
    @test_throws MethodError native_constant_custom.(fill(CustomElement(), 3))
    for (spec, native, E) in (
            (observed_storage_rows, native_constant_observed, ObservedElement),
            (throwing_storage_rows, native_constant_throwing, ThrowingElement))
        storage_reads[] = 0
        prepared = prepare(spec)
        @test storage_reads[] == 0
        for n in (0, 3)
            values = fill(E(), n)
            storage_reads[] = 0
            actual = capture(() -> prepared(values))
            actual_reads = storage_reads[]
            storage_reads[] = 0
            expected = capture(() -> native.(values))
            @test actual == expected
            @test actual_reads == storage_reads[]
            @test storage_reads[] == (n == 0 ? 0 : E === ThrowingElement ? 1 : n)
        end
    end
    ragged = prepare(unused_ragged_rows)
    for values in (Vector{Bool}[], [Bool[], [true], [false, true]])
        @test ragged(values) == native_constant_ragged.(values)
    end
    missing = Vector{Vector{Bool}}(undef, 3)
    @test_throws UndefRefError ragged(missing)
    @test_throws UndefRefError native_constant_ragged.(missing)
end
end
