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
