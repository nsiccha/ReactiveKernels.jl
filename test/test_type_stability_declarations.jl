module TypeStabilityDeclarationTests
using Test, ReactiveKernels
const RK = ReactiveKernels

opaque(value) = Base.inferencebarrier(value)
@kernel scalar_local(x::Int) = begin
    y::Float64 = opaque(x)
    return y
end
@kernel plate_local(xs::Vector{Int}) = begin
    ys = plate(xs) do x
        y::Float64 = opaque(x)
        y
    end
    return ys
end
@kernel abstract_local(x::Float64) = begin
    y::Integer = x
    return y
end
@kernel abstract_plate(xs::Vector{Float64}) = begin
    ys = plate(xs) do x
        y::Integer = x
        y
    end
    return ys
end
native_integer(x) = (local y::Integer = x; y)

# Julia's assignment bypasses convert when the value already satisfies an
# abstract declaration. Inferring convert alone would wrongly prove a throw.
abstract type AbstractToken end
struct Token <: AbstractToken
    value::Int
end
Base.convert(::Type{AbstractToken}, ::Token) = error("convert must be bypassed")
@kernel compatible_abstract(x::Token) = begin
    y::AbstractToken = x
    return y
end
@kernel compatible_abstract_plate(xs::Vector{Token}) = begin
    ys = plate(xs) do x
        y::AbstractToken = x
        y
    end
    return ys
end
native_token(x) = (local y::AbstractToken = x; y)

function audited_types(p, argument_types; legacy_declares = false)
    found = RK._UninferredValue[]
    types = RK._uninferred_values!(found, p, argument_types, Symbol[], legacy_declares)
    found, types
end
output_type(p, types) = types[RK.canon_id(p.graph, only(p.want).id)]

@testset "value audit follows authored local assignment" begin
    scalar = @test_logs min_level = Base.CoreLogging.Warn prepare(scalar_local;
        type_stability = :error, type_stability_level = :values)
    @test scalar(2) === 2.0
    @test isempty(RK._uninferred_values(scalar, (Int,)))
    cells = @test_logs min_level = Base.CoreLogging.Warn prepare(plate_local;
        type_stability = :error, type_stability_level = :values)
    for xs in (Int[], [2], collect(1:7))
        @test cells(xs) == Float64.(xs)
        @test eltype(cells(xs)) === Float64
    end
    @test isempty(RK._uninferred_values(cells, (Vector{Int},)))

    # A value conversion does not certify the callable's internal code. The
    # full default executable audit must still report this opaque helper.
    @test !isempty(RK._level_code_findings(:all, scalar, (Int,)))
    @test !isempty(RK._level_code_findings(:all, cells, (Vector{Int},)))
    @test_throws RK.TypeInstabilityError prepare(scalar_local; type_stability = :error)
    @test_throws RK.TypeInstabilityError prepare(plate_local; type_stability = :error)
end

@testset "value metadata supplies no declaration" begin
    for operation in (identity, opaque), legacy_declares in (false, true)
        g = Graph()
        x = value!(g, :input, Int)
        y = value!(g, :metadata, Float64)
        add!(g, x => y, operation)
        p = plan(g; have = (x,), want = (y,))
        found, types = audited_types(p, (Int,); legacy_declares)
        @test y.declaration === nothing
        @test output_type(p, types) === (operation === identity ? Int : Any)
        @test isempty(found) === (operation === identity)
        if operation === opaque
            @test only(found).value === y
        end
    end
    g = Graph()
    y = value!(g, :bound_metadata, Float64)
    add!(g, () => y, RK._BoundConstant(2))
    p = plan(g; want = (y,))
    found, types = audited_types(p, (); legacy_declares = true)
    @test isempty(found)
    @test output_type(p, types) === Int
end

@testset "abstract source declarations use Julia conversion typing" begin
    scalar = @test_logs min_level = Base.CoreLogging.Warn prepare(abstract_local;
        type_stability = :error)
    found, types = audited_types(scalar.plan, (Float64,))
    @test isempty(found)
    @test output_type(scalar.plan, types) === Int
    @test scalar(3.0) === native_integer(3.0) === 3
    @test_throws InexactError scalar(3.5)
    @test_throws InexactError native_integer(3.5)
    cells = @test_logs min_level = Base.CoreLogging.Warn prepare(abstract_plate;
        type_stability = :error)
    for xs in (Float64[], [3.0], Float64.(1:7))
        @test cells(xs) == native_integer.(xs)
        @test eltype(cells(xs)) === Int
    end
    @test_throws InexactError cells([3.5])
    token = Token(7)
    same = @test_logs min_level = Base.CoreLogging.Warn prepare(compatible_abstract;
        type_stability = :error)
    found, types = audited_types(same.plan, (Token,))
    @test isempty(found)
    @test output_type(same.plan, types) === Token
    @test same(token) === native_token(token) === token
    @test Base._return_type(RK._declared_body_value, Tuple{Type{AbstractToken},Token}) === Token
    token_cells = @test_logs min_level = Base.CoreLogging.Warn prepare(compatible_abstract_plate;
        type_stability = :error)
    for xs in (Token[], [token], [Token(i) for i in 1:7])
        @test token_cells(xs) == native_token.(xs)
        @test eltype(token_cells(xs)) === Token
    end
end
end
