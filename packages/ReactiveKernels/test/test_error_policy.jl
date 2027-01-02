using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Enzyme, Test

module ErrorPolicyFixture
using ReactiveKernels

@traceable function checked_square(x)
    x > 0 || throw(ArgumentError("positive x required"))
    @assert x != -2 "asserted square"
    x * x
end
@traceable function checked_total(X)
    total = 0.0
    for i in eachindex(X)
        total += checked_square(X[i])
    end
    total
end
@traceable function checked_nested_difference(X, mu)
    Y = X .- mu
    total = 0.0
    for i in eachindex(Y)
        total += Y[i] * Y[i]
        if Y[i] < 0
            Y[i] > -2 || throw(ArgumentError("nested guard"))
        end
    end
    total
end
@kernel score(x) = checked_square(x) + 1
@kernel total(X) = checked_total(X)
@kernel nested(X, mu) = checked_nested_difference(X, mu)
@kernel dotted(X) = sum(checked_square.(X))
@kernel converted(X) = sum(Float64.(view(X, 1:length(X))))
@traceable third(x)::Float32 = x[1] / 3
@traceable whole(x)::Int = x[1]
@traceable function checked_third(x::Vector{T})::T where {T}
    x[1] > 0 || throw(ArgumentError("positive entry required"))
    return x[1] / 3.0
end
@kernel rounded(x) = third(x)
@kernel integral(x) = whole(x)
@kernel guarded(x) = checked_third(x)
@kernel assertion(x) = begin
    result = begin
        @assert x != 2 "visible assertion"
        x * x
    end
    return result
end
@kernel message(x) = begin
    result = begin
        x > 0 || throw(ArgumentError(error("message must not be evaluated")))
        x * x
    end
    return result
end
@kernel direct(x) = begin
    result = begin
        x > 0 || throw(ArgumentError("direct guard"))
        @assert x != -2 "direct assertion"
        x * x
    end
    return result
end
# A union of types is called as a function too.
struct Meters <: Real
    value::Float64
end
const Numbers = Union{Int,Float64}
const Lengths = Union{Float64,Meters}
const Entries = Union{Float64,ComplexF64}
@kernel union_dotted(X) = sum(Numbers.(X))
@kernel union_called(x) = 2 * Numbers(x)
@kernel own_union_dotted(X) = sum(Lengths.(X))
@kernel base_union_dotted(X) = sum(Entries.(X))
opaque(x) = (x > 0 || throw(ArgumentError("opaque")); x * x)
@kernel opaque_score(x) = opaque(x)
@kernel bound_score(x, data) = begin
    seed = checked_square(data)
    result = seed + x
    return result
end
# What is left of these after preparation has the throw in an expression, a block and a cell.
@kernel bound_statement(x, data) = y = data * checked_square(x)
@kernel bound_branch(x, data) = y = data > 0 ? checked_square(x) : -x
@kernel bound_block(x, data) = begin
    y = let c = sin(data)
        x > 0 || throw(ArgumentError("direct guard"))
        x * x + c - c
    end
end
@kernel bound_plate(X, data) = y = sum(plate(X) do x; data * checked_square(x); end)
end

@testset "opt-in visible throw stripping" begin
    F = ErrorPolicyFixture
    @test_throws ArgumentError F.checked_square(-1.0)
    @test_throws ArgumentError prepare(F.score)(-1.0)
    @test prepare(F.score; on_error = :ignore)(-1.0) == 2.0
    @test prepare(F.score; on_error = :ignore)(-2.0) == 5.0
    @test prepare(F.score)(2.0) == 5.0
    @test_throws ArgumentError prepare(F.score)(-1.0)
    @test_throws ArgumentError prepare(F.direct)(-1.0)
    @test_throws AssertionError prepare(F.assertion)(2.0)
    @test prepare(F.assertion; on_error = :ignore)(2.0) == 4.0
    @test prepare(F.message; on_error = :ignore)(-1.0) == 1.0
    @test prepare(F.direct; on_error = :ignore)(-2.0) == 4.0
    @test prepare(F.total; on_error = :ignore)([2.0, -1.0, 3.0]) == 14.0
    @test prepare(F.dotted; on_error = :ignore)([2.0, -1.0, 3.0]) == 14.0
    @test prepare(F.converted; on_error = :ignore)(Float32[2, -1, 3]) === 4.0
    @test_throws ArgumentError prepare(F.nested)([-3.0, 2.0], 0.5)
    @test prepare(F.nested; on_error = :ignore)([-3.0, 2.0], 0.5) == 14.5
    @test_throws ArgumentError prepare(F.opaque_score; on_error = :ignore)(-1.0)
    @test_throws ArgumentError prepare(F.score; on_error = :anything_else)
    @test_throws ArgumentError prepare(F.bound_score; bound = (; data = -2.0))
    @test prepare(F.bound_score; bound = (; data = -2.0), on_error = :ignore)(3.0) == 7.0
    @test_throws ArgumentError prepare(F.bound_score; bound = (; data = -2.0))
    @test prepare(F.bound_score; bound = (; data = -3.0), on_error = :ignore)(3.0) == 12.0
    cache = PreparationCache()
    @test prepare!(cache, F.score; on_error = :ignore)(-2.0) == 5.0
    @test_throws ArgumentError prepare!(cache, F.score)(-2.0)
    @test prepare!(cache, F.bound_score; bound = (; data = -2.0), on_error = :ignore)(3.0) == 7.0
    @test prepare!(cache, F.bound_score; bound = (; data = -3.0), on_error = :ignore)(3.0) == 12.0
    @test_throws ArgumentError prepare!(cache, F.bound_score; bound = (; data = -2.0))
end

@testset "visible checks and declared return types" begin
    F = ErrorPolicyFixture
    for on_error in (nothing, :ignore)
        rounded = prepare(F.rounded; on_error)
        integral = prepare(F.integral; on_error)
        for kernel in (rounded, prepare_nonallocating(rounded, [1.0]))
            @test kernel([1.0]) === Float32(1 / 3)
        end
        for kernel in (integral, prepare_nonallocating(integral, [1.0]))
            @test kernel([1.0]) === 1
            @test_throws InexactError kernel([1.5])
        end
    end
    @test_throws ArgumentError prepare(F.guarded)(Float32[-1])
    @test prepare(F.guarded; on_error = :ignore)(Float32[-1]) === Float32(-1 / 3)
end

@testset "throws that a call of a bound kernel leaves out: $name" for name in (:bound_statement, :bound_branch, :bound_block, :bound_plate)
    kernel, cache = getfield(ErrorPolicyFixture, name), PreparationCache()
    argument(x) = name === :bound_plate ? [x] : x
    # Strict and lenient in turn, each alone and with one cache for several data.
    for data in (1.0, 1.0, 2.0)
        factor = name in (:bound_statement, :bound_plate) ? data : 1.0
        for bind in ((; kw...) -> prepare(kernel; bound = (; data), kw...), (; kw...) -> prepare!(cache, kernel; bound = (; data), kw...))
            strict, lenient = bind(), bind(; on_error = :ignore)
            @test strict(argument(3.0)) ≈ 9.0 * factor
            @test lenient(argument(3.0)) ≈ 9.0 * factor
            @test lenient(argument(-3.0)) ≈ 9.0 * factor
            @test_throws ArgumentError strict(argument(-3.0))
        end
    end
end

@testset "a union of types as the callee, on_error = $on_error" for on_error in (nothing, :ignore)
    F = ErrorPolicyFixture
    @test prepare(F.union_dotted; on_error)([1.5, 2.0]) === 3.5
    @test prepare(F.union_dotted; on_error)([1, 2]) === 3
    @test prepare(F.union_called; on_error)(1.5) === 3.0
    @test prepare(F.own_union_dotted; on_error)([1.5, 2.0]) === 3.5
    @test prepare(F.base_union_dotted; on_error)([1.5, 2.0]) === 3.5
    @test prepare(F.base_union_dotted; on_error)([1.5, 2.0 + 1im]) === 3.5 + 1im
end

@testset "reused arrays and a gradient behind a union of types" begin
    F = ErrorPolicyFixture
    X = [1.5, 2.0]
    for kernel in (prepare(F.union_dotted), prepare_nonallocating(prepare(F.union_dotted), X))
        @test kernel(X) === 3.5 && kernel(2 .* X) === 7.0
        gradient = prepare_ad(kernel, AutoEnzyme(; mode = Enzyme.Reverse), X; active = :X)
        @test ad_value_and_gradient(gradient, X) == (3.5, [1.0, 1.0])
        @test ad_value_and_gradient(gradient, 2 .* X) == (7.0, [1.0, 1.0])
    end
end

@testset "the module of a union of types" begin
    F = ErrorPolicyFixture
    home = ReactiveKernels._parentmodule
    julias(T) = ReactiveKernels._module_root(home(T)) in (Base, Core)
    @test all(julias, (F.Numbers, F.Entries, VecOrMat, StridedVecOrMat, Union{Missing,T} where T))
    @test all(T -> home(T) === F, (F.Lengths, Union{F.Meters,Int}, Union{Missing,Int,F.Meters},
                                   Union{Missing,T} where T<:F.Meters,
                                   Union{ReactiveKernels.LinearAlgebra.UniformScaling{Int},F.Meters}))
end
