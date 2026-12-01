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

module TypeAuditNonreturningReview
using ReactiveKernels, Test
const RK = ReactiveKernels
always_throw(x::Float64) = throw(DomainError(x, "original unconditional failure"))
opaque(x) = Base.inferencebarrier(x)
@kernel dead_dependent(x::Float64) = begin
    y::Float64 = always_throw(x)
    z = opaque(y)
    return z
end
@kernel dead_typed_chain(x::Float64) = begin
    y::Float64 = always_throw(x)
    z::Float64 = opaque(y)
    out = opaque(z)
    return out
end
@kernel reachable_opaque(take::Bool, x::Float64) = begin
    y::Float64 = take ? always_throw(x) : x
    z = opaque(y)
    return z
end
@kernel inactive_child(take::Bool, x::Float64) = begin
    result = take ? dead_dependent(x) : x
    return result
end
@kernel unknown_plate(xs) = begin
    cells = plate(xs) do x
        1.0
    end
    return cells
end

@testset "a nonreturning producer has no converted output" begin
    @test Base._return_type(always_throw, Tuple{Float64}) === Union{}
    for spec in (dead_dependent, dead_typed_chain)
        k = prepare(spec; type_stability = :error)
        @test isempty(RK._uninferred_values(k, (Float64,)))
        found = RK._UninferredValue[]
        types = RK._uninferred_values!(found, k.plan, (Float64,), Symbol[], false)
        @test types[RK.canon_id(k.plan.graph, only(k.plan.want).id)] === Union{}
        @test isempty(RK._level_code_findings(:all, k, (Float64,)))
        err = try k(2.0); nothing catch error; error end
        @test err isa DomainError
        @test err.val === 2.0
        @test err.msg == "original unconditional failure"
    end
    # A branch that can return still exposes its reachable opaque result.
    live = prepare(reachable_opaque; type_stability = :warn)
    @test live(false, 2.0) === 2.0
    @test !isempty(RK._uninferred_values(live, (Bool, Float64)))
    @test_throws RK.TypeInstabilityError prepare(reachable_opaque; type_stability = :error)
    conditional = prepare(inactive_child; type_stability = :error)
    @test conditional(false, 2.0) === 2.0
    @test_throws DomainError conditional(true, 2.0)
    # An authored plate's unknown result remains unknown, not proven bottom.
    op = only(r.op for r in plan(unknown_plate).recipes if r.op isa RK._AuthoredPlateOp)
    found = RK._UninferredValue[]
    @test RK._checked_recipe_type!(found, op, (Any,), Symbol[]) === nothing
    @test RK._value_audit_recipe_type!(found, op, (Any,), Symbol[]) === nothing
    rows = prepare(unknown_plate; type_stability = :warn)
    @test isempty(rows(Float64[]))
    @test rows([1.0, 2.0]) == [1.0, 1.0]
end
end

module TypeAuditPreparedBottomReview
using ReactiveKernels, Test
const RK = ReactiveKernels
always_throw(x::Float64) = throw(DomainError(x, "embedded unconditional failure"))
opaque(x) = Base.inferencebarrier(x)
@kernel dead_child(x::Float64) = begin
    y::Float64 = always_throw(x)
    return y
end
@kernel live_child(x::Float64) = begin
    y::Float64 = x + 1.0
    return y
end
@kernel unknown_child(x) = x
@kernel empty_plate_child(xs::Vector{Float64}) = begin
    ys = plate(xs) do x
        y::Float64 = always_throw(x)
        y
    end
    return ys
end
@kernel empty_scan_child(xs::Vector{Float64}) = begin
    ys = scan(xs; init=0.0) do carry, x
        y::Float64 = always_throw(x)
        (y, y)
    end
    return ys
end
function dependent_plan(child)
    g = Graph()
    x = value!(g, :x, Float64)
    y = value!(g, :child_result, Float64;
        declaration=RK._AuthoredDeclaration(Float64, :local))
    z = value!(g, :opaque_result, Any)
    add!(g, x => y, child)
    add!(g, y => z, opaque)
    plan(g; have=(x,), want=(z,))
end
function multiwant_child()
    g = Graph()
    x = value!(g, :x, Float64)
    y = value!(g, :dead_want, Float64;
        declaration=RK._AuthoredDeclaration(Float64, :local))
    live = value!(g, :live_want, Float64)
    add!(g, x => y, always_throw)
    add!(g, x => live, identity)
    prepare(plan(g; have=(x,), want=(live, y)); type_stability=:warn)
end
checked(child, types) = RK._checked_recipe_type!(RK._UninferredValue[], child, types, Symbol[])
audited(child, types) = RK._value_audit_recipe_type!(RK._UninferredValue[], child, types, Symbol[])
@testset "embedded prepared result preserves proven bottom" begin
    child = prepare(dead_child; type_stability=:error)
    @test checked(child, (Float64,)) === nothing
    @test audited(child, (Float64,)) === Union{}
    p = dependent_plan(child)
    @test count(r -> r.op isa RK.PreparedKernel, p.recipes) == 1
    found = RK._UninferredValue[]
    types = RK._uninferred_values!(found, p, (Float64,), Symbol[], false)
    @test isempty(found)
    @test types[RK.canon_id(p.graph, only(p.want).id)] === Union{}
    k = prepare(p; type_stability=:error)
    @test isempty(RK._level_code_findings(:all, k, (Float64,)))
    err = try k(2.0); nothing catch error; error end
    @test err isa DomainError
    @test err.val === 2.0
    @test err.msg == "embedded unconditional failure"
    pair = multiwant_child()
    @test checked(pair, (Float64,)) === nothing
    @test audited(pair, (Float64,)) === Union{}
    @test_throws DomainError pair(2.0)

    # A returning child still exposes its downstream opaque value.
    live = prepare(live_child; type_stability=:error)
    @test audited(live, (Float64,)) === Float64
    live_plan = dependent_plan(live)
    live_kernel = prepare(live_plan; type_stability=:warn)
    @test live_kernel(2.0) === 3.0
    @test !isempty(RK._uninferred_values(live_kernel, (Float64,)))
    @test_throws RK.TypeInstabilityError prepare(live_plan; type_stability=:error)

    # Unknown WANT evidence is not bottom. Structured empty domains can
    # return even when every cell or step would throw if it ran.
    unknown = prepare(unknown_child; type_stability=:warn)
    @test checked(unknown, (Any,)) === nothing
    @test audited(unknown, (Any,)) === nothing
    @test unknown(2.0) === 2.0
    for spec in (empty_plate_child, empty_scan_child)
        rows = prepare(spec; type_stability=:warn)
        @test audited(rows, (Vector{Float64},)) !== Union{}
        @test isempty(rows(Float64[]))
        @test_throws DomainError rows([2.0])
    end
end
end
