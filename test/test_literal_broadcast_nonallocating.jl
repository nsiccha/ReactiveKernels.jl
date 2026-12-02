module LiteralBroadcastNonallocatingTests
using ReactiveKernels, MutatingFunctions, Test
include(joinpath(@__DIR__, "type_stability_audit.jl"))

const pow_alias = ^
@kernel inverse(x) = begin
    y = x .^ -1
end
@kernel inverse_call(x) = begin
    y = (^).(x, -1)
end
@kernel inverse_alias(x) = begin
    y = pow_alias.(x, -1)
end
@kernel inverse_qualified(x) = begin
    y = Base.:^.(x, -1)
end
@kernel fused(x) = begin
    y = sum(2 .* ((x .+ 1) .^ -2))
end
@kernel guarded(x, active) = begin
    y = active ? sum(x .^ -1) : 0.0
end
@kernel stable(x) = begin
    y = sum(exp.(x) .^ 2)
end
@kernel square_total(x) = begin
    y = sum((x .* 2) .^ 2)
end
@kernel runtime_power_total(x, exponent) = begin
    y = sum(x .^ exponent)
end
struct LiteralAtom
    value::Int
end
Base.:^(x::LiteralAtom, n::Integer) = x.value + n
Base.literal_pow(::typeof(^), x::LiteralAtom, ::Val{-1}) = x.value + 100

@testset "nonallocating literal broadcasts preserve Julia dispatch" begin
    for spec in (inverse, inverse_call),
        x in ([2, 4], Int[], reshape([2, 4, 8, 16], 2, 2),
              [0.0, -0.0, 2.0], [LiteralAtom(2), LiteralAtom(4)])
        saved = deepcopy(x)
        expected = x .^ -1
        for simplify in (true, false)
            k = prepare_nonallocating(spec, x; simplify)
            @test isequal(k(x), expected)
            @test typeof(k(x)) === typeof(expected)
            @test isequal(k(x), expected)
            @test isequal(x, saved)
        end
    end
    for spec in (inverse_alias, inverse_qualified)
        @test_throws DomainError prepare_nonallocating(spec)([2, 4])
        x = [LiteralAtom(2), LiteralAtom(4)]
        @test prepare_nonallocating(spec, x)(x) == [1, 3]
    end
    k = prepare_nonallocating(fused, [2, 4])
    source = code_expr(k)
    for n in (0, 1, 5, 129)
        x = fill(2, n)
        @test k(x) == sum(2 .* ((x .+ 1) .^ -2))
        @test code_expr(k) == source
    end
    @test prepare_nonallocating(inverse; bound=(x=[2, 4],))() == [0.5, 0.25]
    reactive = prepare_reactive_nonallocating(inverse)
    state = reactive([2, 4])
    xport, yport = statevalue(state, inverse.x), statevalue(state, inverse.y)
    @test get!(state, yport) == [0.5, 0.25]
    set!(state, xport, [4, 8])
    @test get!(state, yport) == [0.25, 0.125]
    # The inactive branch must not read or dispatch on its incompatible input.
    @test prepare_nonallocating(guarded)(["unread"], false) === 0.0
    for simplify in (true, false)
        x = [-2.0, 0.0, 2.0]
        @test prepare_nonallocating(stable, x; simplify)(x) ≈ sum(exp.(x) .^ 2)
    end
end

@testset "literal-power cache reads retain concrete types" begin
    recurse = ReactiveKernels._code_recursion(Val(:all))
    for (spec, native, T) in ((inverse, x -> x .^ -1, Int),
                               (fused, x -> sum(2 .* ((x .+ 1) .^ -2)), Int),
                               (square_total, x -> sum((x .* 2) .^ 2), Float32),
                               (square_total, x -> sum((x .* 2) .^ 2), Float64))
        exemplar = fill(T(2), 8)
        k = prepare_nonallocating(spec, exemplar)
        source = code_expr(k)
        @test isempty(TypeStabilityAudit.findings(k, (typeof(exemplar),); recurse))
        # A concrete result alone does not detect an Any-valued cache read.
        for n in (0, 8, 129)
            x = fill(T(3), n)
            original = copy(x)
            @test k(x) == native(x)
            @test typeof(k(x)) === typeof(native(x))
            @test x == original
            @test code_expr(k) == source
        end
    end
    x = [2.0, 3.0]
    k = prepare_nonallocating(runtime_power_total, x, 2)
    @test k(x, 2) == sum(x .^ 2)
    @test k(x, 3) == sum(x .^ 3)
end
end

module LiteralPrivateUpdateTests
using ReactiveKernels, MutatingFunctions, Test

const pow_alias = ^
@traceable function alias_update(x)
    dest = copy(x)
    for i in eachindex(dest)
        dest[i] = pow_alias(dest[i], -1)
    end
    dest
end
@traceable function qualified_update(x)
    dest = copy(x)
    for i in eachindex(dest)
        dest[i] = Base.:^(dest[i], -1)
    end
    dest
end

# This owned, isbits number makes the unsigned-literal distinction observable
# without overriding any method on a foreign operand type.
struct UpdateAtom <: Number
    value::Int
end
Base.:(==)(a::UpdateAtom, b::UpdateAtom) = a.value == b.value
Base.:^(x::UpdateAtom, n::UInt8) = UpdateAtom(x.value + Int(n))
Base.literal_pow(::typeof(^), x::UpdateAtom, ::Val{0x01}) = UpdateAtom(x.value + 100)
@traceable function unsigned_update(x)
    dest = copy(x)
    for i in eachindex(dest)
        dest[i] = dest[i]^0x01
    end
    dest
end

@kernel alias_kernel(x) = begin
    y = alias_update(x)
end
@kernel qualified_kernel(x) = begin
    y = qualified_update(x)
end
@kernel unsigned_kernel(x) = begin
    y = unsigned_update(x)
end

_update_nodes(ex::Expr) = 1 + sum(_update_nodes, ex.args; init = 0)
_update_nodes(ex) = 1

@testset "private update loops preserve literal-power syntax and ownership" begin
    for (spec, native) in ((alias_kernel, alias_update),
                           (qualified_kernel, qualified_update))
        k = prepare_nonallocating(spec, [2.0, 4.0])
        @test any(op -> op isa ReactiveKernels._CopyForUpdate, k.callables)
        for x in ([2.0, 4.0], [8.0, 16.0, 32.0], Float64[])
            original = copy(x)
            @test k(x) == native(x)
            @test x == original
        end
        old = k([2.0, 4.0])
        saved = copy(old)
        result = k(old)
        @test result == native(saved)
        @test !Base.mightalias(result, old)
        @test old == saved
        integers = prepare_nonallocating(spec, [1, 1])
        @test any(op -> op isa ReactiveKernels._CopyForUpdate, integers.callables)
        @test integers([1, 1]) == [1, 1]
        @test_throws DomainError native([2, 4])
        @test_throws DomainError integers([2, 4])
        larger = prepare_nonallocating(spec, ones(129))
        @test _update_nodes(code_expr(k)) == _update_nodes(code_expr(larger))
    end
    k = prepare_nonallocating(unsigned_kernel, [UpdateAtom(2), UpdateAtom(4)])
    @test any(op -> op isa ReactiveKernels._CopyForUpdate, k.callables)
    for x in ([UpdateAtom(2), UpdateAtom(4)], [UpdateAtom(8)], UpdateAtom[])
        original = copy(x)
        @test k(x) == unsigned_update(x)
        @test [v.value for v in k(x)] == [v.value + 1 for v in x]
        @test x == original
    end
end
end
