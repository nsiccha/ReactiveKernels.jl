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

# A cell as a hurdle count regression has it: a lazy branch on the live
# parameters, in its arm a branch on the observation, and in that one's arm a
# law whose own density is a lazy branch. With the observations bound,
# preparation rebuilds each branch around the parts it computes from them, the
# law's inside the function of the arm that calls it. The typed rate gives the
# cell a check of its own, so the plate has a checked loop.
branch_log_normalizer(observed) = sum(log, 1:Int(observed); init = 0.0)
@kernel branch_count_law(rate::Float64) = begin
    log_rate::Float64 = log(rate)
    rate::Float64 = exp(log_rate)
    logpdf(observed::Real)::Float64 = begin
        lp::Float64 = observed >= 0 ?
            (observed == 0 ? -rate :
                observed * log_rate - rate - branch_log_normalizer(observed)) : -Inf
        lp
    end
end
@kernel branch_count_rate(log_rate::Float64) = exp(log_rate)
@kernel branch_rows(etas, ys, p0::Float64) = begin
    cells = plate(etas, ys) do eta, y
        rate = branch_count_rate(eta)
        rate > 0 && ((p0 >= 0) & (p0 <= 1)) ?
            (y == 0 ? log(p0) :
                log1p(-p0) + branch_count_law(; log_rate = eta).logpdf(y) -
                log(-expm1(-rate))) : -Inf
    end
    total = sum(cells)
    return total
end
branch_reference(eta, y, p0) = y == 0 ? log(p0) :
    log1p(-p0) + y * eta - exp(eta) - branch_log_normalizer(y) - log(-expm1(-exp(eta)))
# `Float64` cells in a container the run-time guard does not read
# (`_plate_guard_argument_type`): the checked loop runs for it.
struct OpaqueProofVector <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(x::OpaqueProofVector) = size(x.values)
Base.IndexStyle(::Type{OpaqueProofVector}) = IndexLinear()
Base.@propagate_inbounds Base.getindex(x::OpaqueProofVector, i::Int) = x.values[i]
call_bytes(k, etas, p0) = @allocated k(etas, p0)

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

# The checked loop calls the cell's branch as one object. A rebuilt branch that
# an arm's function called as an object in turn entered the generated branch
# call a second time beneath the first; Julia's inference widens that
# recursion, so the cell's value was `Any` and every cell boxed it (two
# allocations per cell). The arm's function now holds the body of that call
# (`_partial_expand_rebuilt_branches`).
@testset "the checked loop calls a branch whose arm holds a rebuilt branch on concrete types" begin
    @test RK._plate_guard_argument_type(OpaqueProofVector) === Any
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for n in (0, 6, 60)
        ys = [mod(i, 4) for i in 1:n]
        etas = [0.1 * mod(i, 7) - 0.2 for i in 1:n]
        opaque = OpaqueProofVector(etas)
        k = prepare(branch_rows; bound = (ys = ys,))
        # The cell's check is not proven for an undeclared operand: the program
        # keeps the checked loop beside the loop without checks.
        @test occursin("_AuthoredCallCheck", string(code_expr(k)))
        expected = sum(Float64[branch_reference(eta, y, 0.3) for (eta, y) in zip(etas, ys)])
        @test k(etas, 0.3) ≈ expected rtol = 1e-14
        @test k(opaque, 0.3) ≈ expected rtol = 1e-14
        call_bytes(k, etas, 0.3), call_bytes(k, opaque, 0.3)
        @test call_bytes(k, etas, 0.3) == 0
        @test call_bytes(k, opaque, 0.3) == 0
        # Its derivative and its check are those of the loop without checks.
        slope = count(iszero, ys) / 0.3 - count(!iszero, ys) / 0.7
        @test ad_gradient(prepare_ad(k, backend, etas, 0.3; active = :p0), etas, 0.3) ≈ slope
        @test ad_gradient(prepare_ad(k, backend, opaque, 0.3; active = :p0), opaque, 0.3) ≈ slope
        n == 0 && continue
        @test_throws MethodError k(Float32.(etas), 0.3)
        @test k(etas, 1.5) == -Inf
        @test k(opaque, 1.5) == -Inf
    end
end
end
