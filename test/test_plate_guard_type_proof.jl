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

# A kernel with two ports for one quantity, as a law has its rate and the
# rate's logarithm. Entered at the logarithm it assigns its declared formal.
@kernel twin_ports(rate::Float64) = begin
    log_rate::Float64 = log(rate)
    rate::Float64 = exp(log_rate)
    logpdf(y::Float64)::Float64 = y * log_rate - rate
end
@kernel twin_rows(xs::Vector{Float64}, shift::Float64) = begin
    cells = plate(xs) do x
        linked = x + shift
        twin_ports(; log_rate = linked).logpdf(x)
    end
    return cells
end
@kernel twin_throwing_rows(xs::Vector{Float64}) = begin
    cells = plate(xs) do x
        argument = throwing_argument(x)
        twin_ports(; log_rate = argument).logpdf(x)
    end
    return cells
end
# The same kernel with a second formal that one statement of its body reads
# alone: that statement does not wait for the other argument.
@kernel twin_and_root(rate::Float64, other::Float64) = begin
    log_rate::Float64 = log(rate)
    rate::Float64 = exp(log_rate)
    logpdf(y::Float64)::Float64 = y * log_rate - rate + sqrt(other)
end
@kernel twin_root_rows(xs::Vector{Float64}, shared::Float64) = begin
    cells = plate(xs) do x
        first = throwing_argument(x)
        second = throwing_shared(shared)
        twin_and_root(; log_rate = first, other = second).logpdf(x)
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

# A formal the called kernel computes itself is checked inside the call. It is
# no argument of the call, so it does not keep the checked loop: the call's
# own check orders the recipe that produces it behind the call's arguments.
@testset "a formal its own kernel computes leaves the argument order to the call" begin
    inner = cell(twin_rows)
    produced = [c for c in inner.checks if c.f isa RK._AuthoredInputCheck &&
        !(RK.canon_id(inner.graph, c.input) in Set(RK.canon_id(inner.graph, v.id) for v in inner.have))]
    # The plan does check the formal it computes.
    @test !isempty(produced)
    @test RK._plate_guards_ordered(inner)
    @test RK._plate_guards_proven(inner, [Float64 for _ in inner.have])
    k = prepare(twin_rows)
    @test !occursin("_AuthoredCallCheck", string(code_expr(k)))
    xs = [-0.5, 0.0, 0.75]
    @test k(xs, 0.25) ≈ [x * (x + 0.25) - exp(x + 0.25) for x in xs] rtol = 1e-15
    @test isempty(k(Float64[], 0.25))

    # A call argument that can throw still comes before the body: every
    # statement of the body reads it, the assignment of the formal among them.
    @test RK._plate_guards_ordered(cell(twin_throwing_rows))
    throwing = prepare(twin_throwing_rows)
    @test occursin("argument first", error_text(() -> throwing([-1.0])))
    @test throwing([0.5]) ≈ [0.25 - exp(0.5)]
    # Two independent arguments that can throw, and a statement of the body
    # that reads one of them alone: the call keeps its checked order, with or
    # without a formal the kernel computes.
    @test !RK._plate_guards_ordered(cell(twin_root_rows))
    root = prepare(twin_root_rows)
    @test occursin("argument first", error_text(() -> root([-1.0], -1.0)))
    @test occursin("shared second", error_text(() -> root([1.0], -1.0)))
    @test root([0.5], 4.0) ≈ [0.25 - exp(0.5) + 2.0]
end
end
