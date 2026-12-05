module PlateGuardTypeProofTests
using ReactiveKernels, DifferentiationInterface, Test
import Enzyme
const RK = ReactiveKernels

@kernel square_float(x::Float64) = x * x
@kernel typed_rows(xs::Vector{Float64}) = begin
    cells = plate(xs) do x
        square_float(x)
    end
    total = sum(cells)
    return total
end
@kernel generic_rows(xs) = begin
    cells = plate(xs) do x
        square_float(x)
    end
    return cells
end
@kernel converted_rows(xs::Vector{Int}) = begin
    cells = plate(xs) do x
        y::Float64 = x
        shifted = y + 0.25
        square_float(shifted)
    end
    return cells
end

throwing_argument(x::Float64) = x < 0 ? error("argument first") : x
@kernel ignores_argument(x::Float64, ignored::Float64) = sqrt(x)
@kernel ordered_rows(xs::Vector{Float64}) = begin
    cells = plate(xs) do x
        argument = throwing_argument(x)
        ignores_argument(-1.0, argument)
    end
    return cells
end
throwing_shared(x::Float64) = x < 0 ? error("shared second") : x
@kernel add_arguments(x::Float64, y::Float64) = x + y
@kernel ordered_arguments(xs::Vector{Float64}, shared::Float64) = begin
    cells = plate(xs) do x
        first = throwing_argument(x)
        second = throwing_shared(shared)
        add_arguments(first, second)
    end
    return cells
end

cell(spec) = only(r.op.kernel.plan for r in plan(spec).recipes if r.op isa RK._AuthoredPlateOp)
nodes(ex::Expr) = 1 + sum(nodes, ex.args; init = 0)
nodes(ex) = 1
native_total(xs) = sum(abs2, xs)
error_text(f) = try f(); "no error" catch err; sprint(showerror, err) end
struct CustomProofVector <: AbstractVector{Float64} end
struct CustomProofIndices <: AbstractVector{Int} end

shift_one(x) = x + 1
function checked_chain()
    # A nested typed formal already produced inside a cell, as in the
    # Poisson log-rate cell. It checks the value instead of converting it.
    cellgraph = Graph()
    x = value!(cellgraph, :x, Any)
    rate = value!(cellgraph, :rate, Float64;
        declaration = RK._AuthoredDeclaration(Float64, :input))
    squared = value!(cellgraph, :squared, Any)
    add!(cellgraph, (x,) => (rate,), identity)
    add!(cellgraph, (rate,) => (squared,), abs2)
    checked = prepare(plan(cellgraph; have = (x,), want = (squared,)))

    prefix = Graph()
    x = value!(prefix, :x, Any)
    shifted = value!(prefix, :shifted, Any)
    add!(prefix, (x,) => (shifted,), shift_one)
    shift = prepare(plan(prefix; have = (x,), want = (shifted,)))

    graph = Graph()
    xs = value!(graph, :xs, Vector;
        declaration = RK._AuthoredDeclaration(Vector, :input))
    ys = value!(graph, :shifted, Any)
    zs = value!(graph, :result, Any)
    add!(graph, (xs,) => (ys,), RK._authored_plate_op(shift, ()))
    add!(graph, (ys,) => (zs,), RK._authored_plate_op(checked, ()))
    plan(graph; have = (xs,), want = (zs,))
end
native_rate(rate::Float64) = rate * rate

@testset "composed plates retain computed formal type checks" begin
    selected = checked_chain()
    stages = [r for r in selected.recipes if r.op isa RK._AuthoredPlateOp]
    @test length(stages) == 2
    inner = last(stages).op.kernel.plan
    have = Set(RK.canon_id(inner.graph, v.id) for v in inner.have)
    @test any(c -> c.f isa RK._AuthoredInputCheck &&
        !(RK.canon_id(inner.graph, c.input) in have), inner.checks)
    @test RK._plate_guards_ordered(inner)
    @test RK._plate_guards_proven(inner, [Float64])
    @test !RK._plate_guards_proven(inner, [Int])
    lowered = RK._lowering_plan(selected)
    @test count(r -> r.op isa RK._AuthoredPlateOp, lowered.recipes) == 1
    k = prepare(selected)
    for n in (0, 3, 129)
        xs = collect(range(0.5; step=0.25, length=n))
        @test k(xs) == native_rate.(xs .+ 1)
    end
    @test isempty(k(Int[]))
    @test_throws MethodError k([1, 2])
    @test_throws MethodError native_rate.([1, 2] .+ 1)
    @test k([1.0, 2.0]) == [4.0, 9.0]
    @test nodes(code_expr(prepare(selected; exemplars=(ones(3),)))) ==
        nodes(code_expr(prepare(selected; exemplars=(ones(129),))))
end

@testset "plate guard proofs use enforced types and retain argument order" begin
    inner = cell(typed_rows)
    @test !isempty(inner.checks)
    @test RK._plate_guards_proven(inner, [Float64])
    @test !RK._plate_guards_proven(inner, [Int])
    @test !RK._plate_guards_proven(inner, [Any])
    op = only(r.op for r in plan(typed_rows).recipes if r.op isa RK._AuthoredPlateOp)
    @test RK._plate_contract_output_type(op, [Vector{Float64}]) === Vector{Float64}
    @test RK._plate_contract_output_type(op, [Float64]) === Float64
    @test RK._plate_contract_output_type(op, [Array{Float64,0}]) === Float64
    @test RK._plate_contract_output_type(op, [Any]) === Any
    @test RK._plate_contract_output_type(op, [CustomProofVector]) === Any
    k = prepare(typed_rows)
    @test !occursin("_AuthoredCallCheck", string(code_expr(k)))
    # The source plan retains its checks even when this lowering proves them.
    @test !isempty(cell(typed_rows).checks)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    ad = prepare_ad(k, backend, [2.0]; active = :xs)
    for n in (0, 3, 129)
        xs = collect(range(0.5; step = 0.25, length = n))
        expected = zero(xs)
        Enzyme.autodiff(Enzyme.Reverse, native_total, Enzyme.Active,
                       Enzyme.Duplicated(xs, expected))
        value, gradient = ad_value_and_gradient(ad, xs)
        @test value ≈ native_total(xs)
        @test gradient ≈ expected
    end
    @test nodes(code_expr(prepare(typed_rows; exemplars = (ones(3),)))) ==
        nodes(code_expr(prepare(typed_rows; exemplars = (ones(129),))))

    generic = prepare(generic_rows)
    @test occursin("_AuthoredCallCheck", string(code_expr(generic)))
    specialized = prepare(generic_rows; exemplars = ([2.0],))
    @test occursin("_AuthoredCallCheck", string(code_expr(specialized)))
    @test specialized([2.0, 3.0]) == [4.0, 9.0]
    @test generic([2.0, 3.0]) == [4.0, 9.0]
    parent = [0.5, 1.0, 2.0, 3.0]
    gathered = Base.SubArray(parent, ([4, 2, 4],))
    nested = Base.SubArray(gathered, ([3, 1],))
    for xs in (view(parent, 2:4), view(parent, 1:2:4), gathered, nested,
               view(parent, 1:0), view(reshape(parent, 2, 2), :, 1))
        @test RK._plate_guard_argument_type(typeof(xs)) === Float64
        @test generic(xs) == abs2.(xs)
    end
    @test RK._plate_guard_argument_type(typeof(nested), true) === typeof(nested)
    @test RK._plate_guard_argument_type(
        SubArray{Float64,1,CustomProofVector,Tuple{Vector{Int}},false}) === Any
    @test RK._plate_guard_argument_type(
        SubArray{Float64,1,Vector{Float64},Tuple{CustomProofIndices},false}) === Any
    @test RK._plate_guard_argument_type(
        SubArray{Int,1,Vector{Float64},Tuple{Vector{Int}},false}) === Any
    @test_throws MethodError generic(view([1, 2, 3], 1:2))
    @test isempty(generic(view([1, 2, 3], 1:0)))
    @test_throws MethodError generic([2, 3])
    @test_throws MethodError generic(2)
    @test isempty(generic(Int[]))
    @test prepare(generic_rows; bound = (xs = [2.0, 3.0],))() == [4.0, 9.0]
    metadata = Graph()
    hint = value!(metadata, :hint, Vector{Float64})
    proof = RK._plate_contract_value_types(plan(metadata; have = hint, want = hint))
    @test proof[RK.canon_id(metadata, hint.id)] === Any

    converted = prepare(converted_rows)
    converted_plan = plan(converted_rows)
    converted_output = only(r.outputs[1] for r in converted_plan.recipes
                            if r.op isa RK._AuthoredPlateOp)
    @test RK._plate_contract_value_types(converted_plan)[
        RK.canon_id(converted_plan.graph, converted_output.id)] === Vector{Float64}
    for xs in (Int[], [1, 2], [typemax(Int)])
        @test converted(xs) == [let y::Float64 = x; (y + 0.25)^2 end for x in xs]
    end
    @test !RK._plate_guards_proven(cell(ordered_rows), [Float64])
    ordered = prepare(ordered_rows)
    @test occursin("argument first", error_text(() -> ordered([-1.0])))
    @test_throws DomainError ordered([1.0])
    @test isempty(ordered(Float64[]))
    @test !RK._plate_guards_ordered(cell(ordered_arguments))
    arguments = prepare(ordered_arguments)
    @test occursin("argument first", error_text(() -> arguments([-1.0], -1.0)))
    @test occursin("shared second", error_text(() -> arguments([1.0], -1.0)))
    @test isempty(arguments(Float64[], -1.0))
end
end
