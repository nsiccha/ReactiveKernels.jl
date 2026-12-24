using ReactiveKernels, ReactiveKernelsFlatPPL, Test

@kernel doubled(x::Float64) = begin
    y = 2 * x
end

# A package's own input, of which a program reads the weight alone.
struct Lists
    lists::Dict{Int,Vector{Int}}
    weight::Float64
end
ReactiveKernelsFlatPPL.translate_input(g::Lists) = (; g.weight)
@kernel reads_weight(g, b) = y = b * g.weight
@kernel reads_lists(g, b) = y = b * g.lists

# A translation that an arm of a condition can use.
root_of(x) = sqrt(x)
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(root_of), args) =
    ReactiveKernelsFlatPPL.Operand("sqrt($(only(args)))", Float64)
@kernel rooted(x::Float64) = y = x > 0 ? root_of(x) : 0.0

@testset "ReactiveKernelsFlatPPL" begin
    @test_throws "package translation of root_of" flatppl_source(rooted, (; x = 1.5))
    @eval ReactiveKernelsFlatPPL.valid_in_arm(ctx, ::typeof(root_of)) = true
    @test occursin("sqrt(ifelse(", flatppl_source(rooted, (; x = 1.5)).text)
    @test flatppl_source(doubled, (; x = 1.5)) isa FlatPPLSource
    @test ReactiveKernelsFlatPPL.translate_call isa Function
    # The printer reads an input through the method above.
    inputs = (; g = Lists(Dict(1 => [2]), 0.5), b = 2.0)
    @test flatppl_source(reads_weight, inputs; have = (:g, :b), want = :y) isa FlatPPLSource
    @test_throws "no field lists in the FlatPPL form" flatppl_source(reads_lists, inputs; have = (:g, :b), want = :y)
    # What a translation writes with.
    @test ReactiveKernelsFlatPPL.Operand("x", Float64).element === Float64
    @test_throws ArgumentError ReactiveKernelsFlatPPL.refuse("no such function")
    # The last of three offsets, and a 2 by 2 matrix from a vector of its columns.
    F = ReactiveKernelsFlatPPL
    offsets = F.input_operand("offsets", [0, 3, 5])
    @test F.gather(offsets, F.Operand("lengthof(offsets)", Int, nothing, (3, 3))).element === Int
    m = F.stack_columns(F.Operand("v", Float64, 4), F.Operand("2", Int, nothing, (2, 2)), 2, 2, Matrix{Float64})
    @test m isa F.MatrixOperand && (m.rows, m.cols) == (2, 2)
end
