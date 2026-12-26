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

# Functions that FlatPPL cannot read, because they write in a loop or throw. Each
# has a graph for FlatPPL alone, a prepared kernel that its translation calls.
function running_total(x)
    y = copy(x)
    for i in 2:length(y)
        y[i] += y[i-1]
    end
    y
end
@kernel total_graph(x) = y = cumsum(x)
const total_flat = prepare(total_graph)
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(running_total), args) =
    ReactiveKernelsFlatPPL.call(ctx, total_flat, args)
@kernel totals(x) = y = running_total(x)
@kernel totals_direct(x) = y = total_flat(x)

factor_times(K, z) = ReactiveKernels.rk_cholesky_lower(K) * z
@kernel function factor_graph(K, z)
    (L, factored) = ReactiveKernels.rk_try_cholesky_lower(K)
    return L * z
end
const factor_flat = prepare(factor_graph)
@kernel factored(K, z) = y = factor_times(K, z)
@kernel factored_direct(K, z) = y = factor_flat(K, z)

# `call` with an ordinary function in place of a prepared kernel.
halved(x) = error("read by its translation alone")
half(x) = x / 2
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(halved), args) =
    ReactiveKernelsFlatPPL.call(ctx, half, args)
@kernel halves(x::Float64) = y = halved(x)
@kernel halves_direct(x::Float64) = y = half(x)

# The core reads a `for` for callers that ask for it, and this package does not.
loop_total(x) = (s = 0.0; for v in x; s += v; end; s)
@kernel loops(x) = y = loop_total(x)

@testset "ReactiveKernelsFlatPPL" begin
    @test_throws "the function `loop_total` has loops or exception handlers, so its lowered code is not translated" flatppl_source(
        loops, (; x = [1.0, 2.0]))
    @test_throws "package translation of root_of" flatppl_source(rooted, (; x = 1.5))
    @eval ReactiveKernelsFlatPPL.valid_in_arm(ctx, ::typeof(root_of)) = true
    @test occursin("sqrt(ifelse(", flatppl_source(rooted, (; x = 1.5)).text)
    @test flatppl_source(doubled, (; x = 1.5)) isa FlatPPLSource
    @test ReactiveKernelsFlatPPL.translate_call isa Function
    # The printer reads an input through the method above.
    inputs = (; g = Lists(Dict(1 => [2]), 0.5), b = 2.0)
    @test flatppl_source(reads_weight, inputs; have = (:g, :b), want = :y) isa FlatPPLSource
    @test_throws "no field lists in the FlatPPL form" flatppl_source(reads_lists, inputs; have = (:g, :b), want = :y)
    # The parts of a record, as a package that writes the program's data asks for them.
    F = ReactiveKernelsFlatPPL
    lists = Lists(Dict(1 => [2]), 0.5)
    @test F.input_parts((; a = 1.0, b = [2, 3])) == [:a => 1.0, :b => [2, 3]]
    @test F.input_parts(lists) == [:lists => lists.lists, :weight => 0.5]
    @test F.input_parts(F.translate_input(lists)) == [:weight => 0.5]
    @test F.input_parts((1.0, [2, 3])) == [:v1 => 1.0, :v2 => [2, 3]]
    @test F.input_parts([lists, lists]) == [:v1 => lists, :v2 => lists]
    # Numbers, arrays, constants and an empty vector have none.
    for y in (1.0, 2, true, [1.0], [1.0 2.0], [[1.0], [2.0]], [(1, 2)], Val(1), (), nothing, "text", Lists[])
        @test F.input_parts(y) === nothing
    end
    @test all(F.is_field_name, (:a, :v1, :_x))
    @test !any(F.is_field_name, (:α, Symbol("a b"), :in, :all))
    # What a translation writes with.
    @test ReactiveKernelsFlatPPL.Operand("x", Float64).element === Float64
    @test_throws ArgumentError ReactiveKernelsFlatPPL.refuse("no such function")
    # The last of three offsets, and a 2 by 2 matrix from a vector of its columns.
    offsets = F.input_operand("offsets", [0, 3, 5])
    @test F.gather(offsets, F.Operand("lengthof(offsets)", Int, nothing, (3, 3))).element === Int
    m = F.stack_columns(F.Operand("v", Float64, 4), F.Operand("2", Int, nothing, (2, 2)), 2, 2, Matrix{Float64})
    @test m isa F.MatrixOperand && (m.rows, m.cols) == (2, 2)
    # A call of a graph from a translation is written as the call of that graph.
    @test flatppl_source(totals, (; x = [1.0, 2.0, 3.0])).text ==
        flatppl_source(totals_direct, (; x = [1.0, 2.0, 3.0])).text
    matrix = (; K = [4.0 2.0; 2.0 3.0], z = [1.0, -1.0])
    @test_throws ArgumentError flatppl_source(factored, matrix)
    @eval ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(factor_times), args) =
        ReactiveKernelsFlatPPL.call(ctx, factor_flat, args)
    graph = flatppl_source(factored, matrix)
    @test graph.dims == (2,) && occursin("cholesky", graph.text)
    @test graph.text == flatppl_source(factored_direct, matrix).text
    # The graph computes what the function does.
    @test factor_flat(matrix.K, matrix.z) ≈ factor_times(matrix.K, matrix.z)
    @test flatppl_source(halves, (; x = 3.0)).text == flatppl_source(halves_direct, (; x = 3.0)).text
end

include("test_plan_rules.jl")
include("test_flatppl_source.jl")
include("test_flatppl_records.jl")
include("test_flatppl_work.jl")
include("test_recursive_helpers.jl")
