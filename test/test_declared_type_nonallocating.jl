module DeclaredTypeNonallocatingTests
using ReactiveKernels, MutatingFunctions, Test

@kernel scalar_local(x) = begin
    y::Float64 = x
    z = (y, typeof(y))
end
@kernel array_local(x) = begin
    y::Vector{Float64} = x
end
@kernel fused_local(x) = begin
    y::Vector{Float64} = x .+ 1
    z = sum(y .^ 2)
end
@kernel typed_child(x::Float64, ignored::Float64) = begin
    y = x + 1
end
@kernel parent(x, ignored) = begin
    y = typed_child(x, ignored)
end

@testset "nonallocating products retain authored declarations" begin
    @test prepare_nonallocating(scalar_local)(2) === (2.0, Float64)
    x = [1, 2]
    y = prepare_nonallocating(array_local)(x)
    @test y == [1.0, 2.0] && y isa Vector{Float64} && y !== x
    @test prepare_nonallocating(fused_local)(x) === 13.0
    @test x == [1, 2]
    checked = prepare_nonallocating(parent)
    @test checked(1.0, 2.0) === 2.0
    @test_throws MethodError checked(1, 2.0)
    @test_throws MethodError checked(1.0, 2)
    @test_throws MethodError prepare_nonallocating(typed_child; bound=(ignored=2,))
    writer = prepare_into(array_local)
    @test writer(zeros(2), x) == [1.0, 2.0]
end
end
