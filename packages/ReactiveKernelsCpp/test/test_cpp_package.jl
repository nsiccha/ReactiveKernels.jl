module TestCppPackage
# The package itself: a translation of a function of your own, and what loading it brings.
using ReactiveKernels, ReactiveKernelsCpp, Test
import ReactiveKernelsCpp as C

twice(x) = error("no Julia source to read")
C.translate_call(ctx, ::typeof(twice), args) =
    (x = C.value(ctx, only(args)); C.Operand("(2.0 * " * x.code * ")", x.T))

@kernel doubled(x::Float64) = begin
    y = twice(x)
end

@testset "ReactiveKernelsCpp" begin
    @test occursin("(2.0 * ", cpp_source(doubled))
    @test cpp_entry(doubled) isa CppEntry
    @test_throws CppEmissionError C.refuse(C.Context(), "no")
end
end
