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
    @recipe rate::Float64 = exp(log_rate)
    logpdf(y::Float64)::Float64 = y * log_rate - rate
end
@kernel twin_rows(xs::Vector{Float64}, shift::Float64) = begin
    cells = plate(xs) do x
        linked = x + shift
        twin_ports(; log_rate = linked).logpdf(x)
    end
    return cells
end
# The same with an assignment that names no type, so that its value is checked.
@kernel checked_twin_ports(rate::Float64) = begin
    log_rate::Float64 = log(rate)
    @recipe rate = exp(log_rate)
    logpdf(y::Float64)::Float64 = y * log_rate - rate
end
@kernel checked_twin_rows(xs::Vector{Float64}, shift::Float64) = begin
    cells = plate(xs) do x
        linked = x + shift
        checked_twin_ports(; log_rate = linked).logpdf(x)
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
    @recipe rate::Float64 = exp(log_rate)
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
    @recipe rate::Float64 = exp(log_rate)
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
# The computed arguments of a cell's call run ahead of its body by their place
# in the plan, where the dependencies alone would not order them.
ordered_by_place(inner) = !RK._plate_guards_ordered(inner; by_place = false) &&
    RK._plate_guards_ordered(inner)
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
    @test ordered_by_place(cell(ordered_rows))
    ordered = prepare(ordered_rows)
    @test occursin("argument first", error_text(() -> ordered([-1.0])))
    @test_throws DomainError ordered([1.0])
    @test isempty(ordered(Float64[]))
    @test ordered_by_place(cell(ordered_arguments))
    arguments = prepare(ordered_arguments)
    @test occursin("argument first", error_text(() -> arguments([-1.0], -1.0)))
    @test occursin("shared second", error_text(() -> arguments([1.0], -1.0)))
    @test isempty(arguments(Float64[], -1.0))
end

@testset "plate contracts combine declarations of aliases and accept partial evidence" begin
    g = Graph()
    declared(T) = RK._AuthoredDeclaration(T, :input)
    x = value!(g, :x, Float64)
    a = value!(g, :a, Float64; declaration = declared(Real))
    b = value!(g, :b, Float64; declaration = declared(Float64))
    y = value!(g, :y, Float64; declaration = declared(Number))
    hint = value!(g, :hint, Vector{Float64})
    for v in (a, b)
        add!(g; inputs = (x,), outputs = (v,), op = abs, cse_key = :magnitude)
    end
    @test RK.canon_id(g, b.id) == a.id
    p = plan(g; have = (a, y, hint), want = (a, y, hint))
    proof = RK._plate_contract_value_types(p; have_types = Dict(y.id => Int))
    @test proof[a.id] === Float64
    @test proof[y.id] === Int
    @test proof[hint.id] === Any
    @test RK._plate_contract_value_types(p)[y.id] === Number
end

# A formal the called kernel computes itself is checked inside the call, unless its
# assignment names a type and so converts the value. It is
# no argument of the call, so it does not keep the checked loop: the call's
# own check orders the recipe that produces it behind the call's arguments.
@testset "a formal its own kernel computes leaves the argument order to the call" begin
    for (rows, checked) in ((twin_rows, false), (checked_twin_rows, true))
        inner = cell(rows)
        produced = [c for c in inner.checks if c.f isa RK._AuthoredInputCheck &&
            !(RK.canon_id(inner.graph, c.input) in Set(RK.canon_id(inner.graph, v.id) for v in inner.have))]
        @test isempty(produced) == !checked
        @test RK._plate_guards_ordered(inner)
        @test RK._plate_guards_proven(inner, [Float64 for _ in inner.have])
        k = prepare(rows)
        @test !occursin("_AuthoredCallCheck", string(code_expr(k)))
        xs = [-0.5, 0.0, 0.75]
        @test k(xs, 0.25) ≈ [x * (x + 0.25) - exp(x + 0.25) for x in xs] rtol = 1e-15
        @test isempty(k(Float64[], 0.25))
    end

    # A call argument that can throw still comes before the body: every
    # statement of the body reads it, the assignment of the formal among them.
    @test RK._plate_guards_ordered(cell(twin_throwing_rows))
    throwing = prepare(twin_throwing_rows)
    @test occursin("argument first", error_text(() -> throwing([-1.0])))
    @test throwing([0.5]) ≈ [0.25 - exp(0.5)]
    # Two independent arguments that can throw, and a statement of the body
    # that reads one of them alone: the call keeps its checked order, with or
    # without a formal the kernel computes.
    @test ordered_by_place(cell(twin_root_rows))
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

const _HOIST_CALLS = Ref(0)
_counted_hoist_norm(nu::Float64) = (_HOIST_CALLS[] += 1; log(nu + 1.0))

@kernel _inner_counted_density(nu::Float64, z::Float64) = begin
    norm::Float64 = _counted_hoist_norm(nu)
    return norm - 0.5 * (nu + 1.0) * log1p(z * z / nu)
end
@kernel _outer_counted_density(nu::Float64, loc::Float64, scale::Float64) = begin
    logpdf(y::Float64)::Float64 = begin
        log_scale::Float64 = log(scale)
        z::Float64 = (y - (1.0 * loc)) / (1.0 * scale)
        return _inner_counted_density(nu, z) - log_scale
    end
end
@kernel _composed_shared_nu(y::Vector{Float64}, mu::Vector{Float64}, nu::Float64, scale::Float64) = begin
    cells = plate(y, mu, nu, scale) do yi, mui, nui, si
        (nui > 0) & (si > 0) ? _outer_counted_density(nui, mui, si).logpdf(yi) : -Inf
    end
    total::Float64 = sum(cells)
    return total
end
@kernel _composed_per_row_nu(y::Vector{Float64}, mu::Vector{Float64}, nus::Vector{Float64}, scale::Float64) = begin
    cells = plate(y, mu, nus, scale) do yi, mui, nui, si
        (nui > 0) & (si > 0) ? _outer_counted_density(nui, mui, si).logpdf(yi) : -Inf
    end
    total::Float64 = sum(cells)
    return total
end

@kernel _inner_pure_density(nu::Float64, z::Float64) = begin
    norm::Float64 = log(nu + 1.0)
    return norm - 0.5 * (nu + 1.0) * log1p(z * z / nu)
end
@kernel _outer_pure_density(nu::Float64, loc::Float64, scale::Float64) = begin
    logpdf(y::Float64)::Float64 = begin
        log_scale::Float64 = log(scale)
        z::Float64 = (y - (1.0 * loc)) / (1.0 * scale)
        return _inner_pure_density(nu, z) - log_scale
    end
end
@kernel _composed_direct_rows(y::Vector{Float64}, mu::Vector{Float64}, nu::Float64, scale::Float64) = begin
    cells = plate(y, mu, nu, scale) do yi, mui, nui, si
        _outer_pure_density(nui, mui, si).logpdf(yi)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel _composed_generic_rows(y, mu, nu, scale) = begin
    cells = plate(y, mu, nu, scale) do yi, mui, nui, si
        (nui > 0) & (si > 0) ? _outer_pure_density(nui, mui, si).logpdf(yi) : -Inf
    end
    total = sum(cells)
    return total
end

@kernel _inner_throwing_body(s::Float64, z::Float64) = begin
    root::Float64 = sqrt(s)
    return root + z
end
@kernel _composed_throwing_arg(xs::Vector{Float64}, s::Float64) = begin
    cells = plate(xs, s) do x, si
        a = throwing_argument(x)
        z::Float64 = (a - 0.5) / 2.0
        _inner_throwing_body(si, z)
    end
    return cells
end
@kernel _inner_int_body(s::Float64, k::Int64) = begin
    root::Float64 = sqrt(s)
    return root + Float64(k)
end
@kernel _composed_unsafe_local(xs::Vector{Float64}, s::Float64) = begin
    cells = plate(xs, s) do x, si
        k::Int64 = x * 0.5
        _inner_int_body(si, k)
    end
    return cells
end

function _composed_density_analytic(y, mu, nu, scale)
    val = 0.0
    dmu = similar(mu)
    dnu = 0.0
    ds = 0.0
    for i in eachindex(y, mu)
        z = (y[i] - mu[i]) / scale
        denom = nu + z * z
        val += log(nu + 1.0) - 0.5 * (nu + 1.0) * log1p(z * z / nu) - log(scale)
        dmu[i] = (nu + 1.0) * z / (scale * denom)
        dnu += 1.0 / (nu + 1.0) - 0.5 * log1p(z * z / nu) +
               0.5 * (nu + 1.0) * z * z / (nu * denom)
        ds += ((nu + 1.0) * z * z / denom - 1.0) / scale
    end
    (; val, dmu, dnu, ds)
end

# A law's location computed in the cell from many values, as in a regression
# with several predictors. The proof that it cannot throw must not depend on
# how many values it reads: each has two possible types, so the combinations
# double with every one.
wide_log_scale(x::Float64) = x < 0 ? error("scale second") : log(x)
@kernel wide_law(location::Float64, scale::Float64) = begin
    log_scale::Float64 = wide_log_scale(scale)
    logpdf(y::Float64)::Float64 = -log_scale - 0.5 * ((y - location) / scale)^2
end
@kernel wide_rows(b::Vector{Float64}, y::Vector{Float64}, x1::Vector{Float64},
                  x2::Vector{Float64}, x3::Vector{Int}, scale::Float64) = begin
    b0::Float64 = b[1]
    b1::Float64 = b[2]
    b2::Float64 = b[3]
    b3::Float64 = b[4]
    cells = plate(y, x1, x2, x3, b0, b1, b2, b3, scale) do y, x1, x2, x3, b0, b1, b2, b3, scale
        wide_law(b0 + b1 * x1 - b2 * x2 / 2 + b3 * x1 * x2 * x3, scale).logpdf(y)
    end
    total = sum(cells)
    return total
end
@kernel wide_throwing_rows(b::Vector{Float64}, y::Vector{Float64}, x1::Vector{Float64},
                           x2::Vector{Float64}, scale::Float64) = begin
    b0::Float64 = b[1]
    b1::Float64 = b[2]
    b2::Float64 = b[3]
    cells = plate(y, x1, x2, b0, b1, b2, scale) do y, x1, x2, b0, b1, b2, scale
        wide_law(b0 + b1 * x1 + b2 * throwing_argument(x2), scale).logpdf(y)
    end
    total = sum(cells)
    return total
end

# A regression that writes out `p` predictors, with and without declared columns.
function wide_regression(p, declared)
    typed(name, T) = declared ? :($name::$T) : name
    xs, bs = [Symbol(:x, j) for j in 1:p], [Symbol(:b, j) for j in 0:p]
    location = Expr(:call, :+, :b0, (:($b * $x) for (b, x) in zip(bs[2:end], xs))...)
    name = Symbol(:wide_regression_, p, declared ? :_typed : :_untyped)
    @eval @kernel $name(b::Vector{Float64}, $(typed(:y, Vector{Float64})), scale::Float64,
                        $((typed(x, Vector{Float64}) for x in xs)...)) = begin
        $((:($(bs[j])::Float64 = b[$j]) for j in 1:(p + 1))...)
        cells = plate(y, $(xs...), $(bs...), scale) do y, $(xs...), $(bs...), scale
            wide_law($location, scale).logpdf(y)
        end
        total = sum(cells)
        return total
    end
end

# 31 predictors read 63 values of two possible types, and 32 read 65: more
# combinations than an `Int` counts (`2^63` is negative, `2^65` is zero).
@testset "counting combinations of types does not overflow" begin
    for n in (4, 5, 62, 63, 64, 65, 200)
        @test RK._combinations_within(fill([Float64, Int], n), 16) == (n <= 4)
    end
    @test RK._combinations_within((), 1)
    n = 5
    for (p, declared) in ((31, true), (32, true), (31, false))
        kernel = wide_regression(p, declared)
        columns = [cos(i * j) for i in 1:n, j in 1:p]
        y, b, scale = [sin(3i) for i in 1:n], [0.1 * sin(j) for j in 1:(p + 1)], 1.4
        bound = (; y, (Symbol(:x, j) => columns[:, j] for j in 1:p)...)
        k = Base.invokelatest(prepare, kernel; bound)
        z = (y .- hcat(ones(n), columns) * b) ./ scale
        @test Base.invokelatest(k, b, scale) ≈ -n * log(scale) - sum(abs2, z) / 2 rtol = 1e-12
    end
end

# Base's `+` of three or more operands is one `afoldl` call, which Julia
# specializes on at most 34 arguments: from 36 operands it is inferred as a
# call that may throw and may not terminate, and it runs as a dynamic call.
# A location of more operands is computed as the binary calls Base's makes
# (`_native_wide_fold`), so the cell's hoisted scale and vector row loop
# remain, and the value is the same to the last bit.
@testset "a location of more operands than Base unrolls keeps the vector row loop" begin
    p, backend = 40, AutoEnzyme(; mode = Enzyme.Reverse)
    kernel = wide_regression(p, true)
    b, scale = [0.1 * sin(j) for j in 1:(p + 1)], 1.4
    for n in (0, 1, 9)
        columns = [cos(i * j) for i in 1:n, j in 1:p]
        y = [sin(3i) for i in 1:n]
        bound = (; y, (Symbol(:x, j) => columns[:, j] for j in 1:p)...)
        k = Base.invokelatest(prepare, kernel; bound)
        @test occursin("_plate_simd_cells", string(code_expr(k)))
        design = hcat(ones(n), columns)
        z = (y .- design * b) ./ scale
        ad = Base.invokelatest(prepare_ad, k, backend, b, scale; active = :b)
        value, gradient = Base.invokelatest(ad_value_and_gradient, ad, b, scale)
        @test value ≈ -n * log(scale) - sum(abs2, z; init = 0.0) / 2 atol = 1e-12
        @test Base.invokelatest(k, b, scale) ≈ value atol = 1e-12
        @test gradient ≈ design' * z ./ scale atol = 1e-12
    end
    # Base's order of operations, for every folded operator.
    for (f, op) in ((:+, +), (:*, *), (:min, min), (:max, max))
        name = Symbol(:wide_fold_, nameof(op))
        @eval @kernel $name(x::Vector{Float64}) = $(Expr(:call, f, (:(x[$i]) for i in 1:p)...))
        x = [1.0 + sin(i) / 3 for i in 1:p]
        @test Base.invokelatest(prepare(Base.invokelatest(getglobal, @__MODULE__, name)), x) === op(x...)
    end
    flags = [isodd(i) for i in 1:p]
    @eval @kernel wide_fold_flags(x::Vector{Bool}) = $(Expr(:call, :&, (:(x[$i]) for i in 1:p)...)) |
        $(Expr(:call, :xor, (:(x[$i]) for i in 1:p)...))
    @test Base.invokelatest(prepare(Base.invokelatest(getglobal, @__MODULE__, :wide_fold_flags)), flags) ===
        (&)(flags...) | xor(flags...)
end

@testset "a location over many values is proven from its source" begin
    inner = cell(wide_rows)
    @test RK._plate_guards_ordered(inner)
    k = prepare(wide_rows)
    @test !occursin("_AuthoredCallCheck", string(code_expr(k)))
    @test occursin("_plate_simd_cells", string(code_expr(k)))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    b, scale = [0.3, -0.7, 1.1, 0.2], 1.4
    design(n) = ([0.2 * i for i in 1:n], [cos(i) for i in 1:n], [i % 3 for i in 1:n])
    x = design(2)
    ad = prepare_ad(k, backend, b, [0.1, 0.2], x..., scale; active = :b)
    for n in (0, 1, 18)
        x1, x2, x3 = design(n)
        y = [sin(3i) for i in 1:n]
        columns = hcat(ones(n), x1, -x2 ./ 2, x1 .* x2 .* x3)
        z = (y .- columns * b) ./ scale
        value, gradient = ad_value_and_gradient(ad, b, y, x1, x2, x3, scale)
        @test value ≈ -n * log(scale) - sum(abs2, z; init = 0.0) / 2 rtol = 1e-13
        @test gradient ≈ columns' * z ./ scale rtol = 1e-12
        @test prepare(wide_rows; bound = (; y, x1, x2, x3))(b, scale) ≈ value rtol = 1e-13
    end
    @test error_text(() -> k(b, [0.1], [0.2], [0.3], [1], -1.0)) == "scale second"

    # An operand that can throw keeps the authored order: the argument first.
    @test ordered_by_place(cell(wide_throwing_rows))
    throwing = prepare(wide_throwing_rows)
    rows(x2, scale) = throwing([0.1, 0.2, 0.3], [0.5], [1.0], [x2], scale)
    @test rows(2.0, 1.0) ≈ -0.5 * (0.5 - 0.9)^2
    @test error_text(() -> rows(-1.0, -1.0)) == "argument first"
    @test error_text(() -> rows(1.0, -1.0)) == "scale second"

    # What each call of the source can return, and the calls it refuses.
    either, float, int = [Float64, Int], [Float64], [Int]
    types = Dict{Symbol,Vector{DataType}}(:a => either, :b => either, :c => float, :i => int)
    proven(ex) = RK._plate_movable_expr_types(RK._ls_resolved_source(ex, @__MODULE__, Set(keys(types))), types)
    @test Set(proven(Expr(:call, :+, (:(a * b) for _ in 1:60)...))) == Set(either)
    @test proven(:(a + c)) == float
    @test proven(:(i * i + 2)) == int
    @test proven(:(i / 2)) == float
    @test proven(:(a + missing_name)) === nothing
    @test proven(:(log(c) + a)) === nothing
    @test proven(:(div(i, i))) === nothing
    @test proven(:(c(a))) === nothing
    @test proven(:(a < b ? a : b)) === nothing
    @test proven(:(a + throwing_argument(c))) === nothing
end

@testset "composed nothrow check arguments hoist shared body work while preserving order" begin
    direct_inner = cell(_composed_direct_rows)
    @test RK._plate_guards_ordered(direct_inner)
    @test RK._plate_guards_proven(direct_inner, [Float64, Float64, Float64, Float64])
    @test !RK._plate_guards_proven(direct_inner, [Float64, Float64, Float64, Float32])
    @test !occursin("_AuthoredCallCheck", string(code_expr(prepare(_composed_direct_rows))))

    k_shared = prepare(_composed_shared_nu)
    k_per_row = prepare(_composed_per_row_nu)
    for n in (0, 5, 17)
        y = [0.3 * i - 1.1 for i in 1:n]
        mu = [0.1 * i - 0.4 for i in 1:n]
        nu, scale = 4.2, 1.3
        expected = _composed_density_analytic(y, mu, nu, scale).val
        _HOIST_CALLS[] = 0
        @test k_shared(y, mu, nu, scale) ≈ expected rtol = 1e-13
        @test _HOIST_CALLS[] == (n > 0 ? 1 : 0)

        _HOIST_CALLS[] = 0
        @test k_shared(y, mu, -1.0, scale) == (n == 0 ? 0.0 : -Inf)
        @test _HOIST_CALLS[] == 0
        _HOIST_CALLS[] = 0
        @test k_shared(y, mu, nu, -0.5) == (n == 0 ? 0.0 : -Inf)
        @test _HOIST_CALLS[] == 0

        nus = [3.0 + 0.25 * i for i in 1:n]
        expected_row = sum(Float64[
            let z = (y[i] - mu[i]) / scale
                log(nus[i] + 1.0) - 0.5 * (nus[i] + 1.0) * log1p(z * z / nus[i]) - log(scale)
            end for i in 1:n])
        _HOIST_CALLS[] = 0
        @test k_per_row(y, mu, nus, scale) ≈ expected_row rtol = 1e-13
        @test _HOIST_CALLS[] == n
    end

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    k_direct = prepare(_composed_direct_rows)
    k_generic = prepare(_composed_generic_rows)
    for n in (0, 6, 17)
        y = [0.25 * i - 0.8 for i in 1:n]
        mu = [-0.15 * i + 0.5 for i in 1:n]
        nu, scale = 3.7, 1.4
        ref = _composed_density_analytic(y, mu, nu, scale)
        @test k_direct(y, mu, nu, scale) ≈ ref.val rtol = 1e-13
        @test k_generic(y, mu, nu, scale) ≈ ref.val rtol = 1e-13
        opaque = OpaqueProofVector(mu)
        @test k_generic(y, opaque, nu, scale) ≈ ref.val rtol = 1e-13
        for (k, mu_arg) in ((k_direct, mu), (k_generic, mu), (k_generic, opaque))
            @test ad_gradient(prepare_ad(k, backend, y, mu_arg, nu, scale; active = :nu),
                              y, mu_arg, nu, scale) ≈ ref.dnu atol = 1e-11 rtol = 1e-11
            @test ad_gradient(prepare_ad(k, backend, y, mu_arg, nu, scale; active = :scale),
                              y, mu_arg, nu, scale) ≈ ref.ds atol = 1e-11 rtol = 1e-11
        end
        @test ad_gradient(prepare_ad(k_direct, backend, y, mu, nu, scale; active = :mu),
                          y, mu, nu, scale) ≈ ref.dmu atol = 1e-11 rtol = 1e-11
        @test ad_gradient(prepare_ad(k_generic, backend, y, mu, nu, scale; active = :mu),
                          y, mu, nu, scale) ≈ ref.dmu atol = 1e-11 rtol = 1e-11
        if n > 0
            @test_throws MethodError k_generic(Float32.(y), mu, nu, scale)
            @test_throws MethodError k_generic(y, mu, Int(4), scale)
        else
            @test k_generic(Float32[], mu, nu, scale) == 0.0
            @test k_generic(y, mu, Int(4), scale) == 0.0
        end
    end

    # A multi-step argument chain that can throw or perform a throwing `:local`
    # conversion stays non-movable, preserving the authored exception order.
    @test ordered_by_place(cell(_composed_throwing_arg))
    k_throw = prepare(_composed_throwing_arg)
    @test occursin("argument first", error_text(() -> k_throw([-1.0], -1.0)))
    @test_throws DomainError k_throw([1.0], -1.0)
    @test isempty(k_throw(Float64[], -1.0))

    @test ordered_by_place(cell(_composed_unsafe_local))
    k_unsafe = prepare(_composed_unsafe_local)
    @test_throws InexactError k_unsafe([0.5], -1.0)
    @test_throws DomainError k_unsafe([2.0], -1.0)
    @test isempty(k_unsafe(Float64[], -1.0))
end

const _LANE_CALLS = Ref(0)
_counted_lane_norm(shape::Float64) = (_LANE_CALLS[] += 1; log(shape) + 0.5)

@kernel _lane_counted_callee(eta::Float64, shape::Float64, y::Float64) = begin
    c::Float64 = _counted_lane_norm(shape)
    r::Float64 = c - eta
    return shape * r - y * exp(r)
end
@kernel _lane_checked_typed(y::Vector{Float64}, eta::Vector{Float64}, shape::Float64) = begin
    cells = plate(y, eta, shape) do yi, etai, s
        (etai > -Inf) & (s > 0.0) ? _lane_counted_callee(etai, s, yi) : -Inf
    end
    total::Float64 = sum(cells)
    return total
end
@kernel _lane_checked_untyped(y, eta, shape) = begin
    cells = plate(y, eta, shape) do yi, etai, s
        (etai > -Inf) & (s > 0.0) ? _lane_counted_callee(etai, s, yi) : -Inf
    end
    total = sum(cells)
    return total
end
@kernel _lane_checked_per_row(y::Vector{Float64}, eta::Vector{Float64}, shapes::Vector{Float64}) = begin
    cells = plate(y, eta, shapes) do yi, etai, s
        (etai > -Inf) & (s > 0.0) ? _lane_counted_callee(etai, s, yi) : -Inf
    end
    total::Float64 = sum(cells)
    return total
end
@kernel _lane_throwing_callee(eta::Float64, shape::Float64, y::Float64) = begin
    c::Float64 = sqrt(shape)
    return c * eta + y
end
@kernel _lane_checked_throwing(y::Vector{Float64}, eta::Vector{Float64}, shape::Float64) = begin
    cells = plate(y, eta, shape) do yi, etai, s
        etai > 0.0 ? _lane_throwing_callee(etai, s, yi) : -yi
    end
    total::Float64 = sum(cells)
    return total
end
@kernel _lane_pure_callee(eta::Float64, shape::Float64, y::Float64) = begin
    c::Float64 = log(shape) + 0.5
    r::Float64 = c - eta
    return shape * r - y * exp(r)
end
@kernel _lane_pure_typed(y::Vector{Float64}, eta::Vector{Float64}, shape::Float64) = begin
    cells = plate(y, eta, shape) do yi, etai, s
        (etai > 0.0) & (s > 0.0) ? _lane_pure_callee(etai, s, yi) : -yi
    end
    total::Float64 = sum(cells)
    return total
end

function _lane_pure_analytic(y, eta, shape)
    val = 0.0
    deta = zeros(Float64, length(eta))
    dshape = 0.0
    for i in eachindex(y, eta)
        if eta[i] > 0.0 && shape > 0.0
            r = log(shape) + 0.5 - eta[i]
            er = exp(r)
            val += shape * r - y[i] * er
            deta[i] = -shape + y[i] * er
            dshape += r + 1.0 - y[i] * er / shape
        else
            val += -y[i]
        end
    end
    (; val, deta, dshape)
end

@testset "lane branch arms with proven checks hoist shared work on first visit" begin
    k_typed = prepare(_lane_checked_typed)
    k_per_row = prepare(_lane_checked_per_row)
    k_untyped = prepare(_lane_checked_untyped)
    k_throwing = prepare(_lane_checked_throwing)

    for n in (0, 5, 17)
        y = [0.4 + 0.2 * i for i in 1:n]
        eta = [0.1 * i - 0.3 for i in 1:n]
        shape = 2.5
        expected = sum(Float64[
            let r = log(shape) + 0.5 - eta[i]
                shape * r - y[i] * exp(r)
            end for i in 1:n])
        _LANE_CALLS[] = 0
        @test k_typed(y, eta, shape) ≈ expected rtol = 1e-13
        @test _LANE_CALLS[] == (n > 0 ? 1 : 0)

        # Invalid shared parameter skips the arm entirely.
        _LANE_CALLS[] = 0
        @test k_typed(y, eta, -1.0) == (n == 0 ? 0.0 : -Inf)
        @test _LANE_CALLS[] == 0

        # All-invalid per-row predicate skips the arm; mixed takes it once.
        _LANE_CALLS[] = 0
        @test k_typed(y, fill(-Inf, n), shape) == (n == 0 ? 0.0 : -Inf)
        @test _LANE_CALLS[] == 0
        if n > 0
            mixed_eta = [isodd(i) ? -Inf : eta[i] for i in 1:n]
            _LANE_CALLS[] = 0
            @test k_typed(y, mixed_eta, shape) == -Inf
            @test _LANE_CALLS[] == (n >= 2 ? 1 : 0)
        end

        # Per-row shape keeps per-row evaluation.
        shapes = [1.5 + 0.1 * i for i in 1:n]
        expected_row = sum(Float64[
            let r = log(shapes[i]) + 0.5 - eta[i]
                shapes[i] * r - y[i] * exp(r)
            end for i in 1:n])
        _LANE_CALLS[] = 0
        @test k_per_row(y, eta, shapes) ≈ expected_row rtol = 1e-13
        @test _LANE_CALLS[] == n
    end

    # Untyped inputs keep the arm's check: a wrong type fails only when taken.
    @test k_untyped([1.0, 2.0], [-Inf, -Inf], Int(2)) == -Inf
    @test k_untyped(Float64[], Float64[], Int(2)) == 0.0
    @test_throws MethodError k_untyped([1.0, 2.0], [0.1, 0.2], Int(2))

    # A throwing shared expression inside a lane arm throws only when taken.
    @test k_throwing([1.0, 2.0], [-0.5, -0.2], -1.0) == -3.0
    @test k_throwing(Float64[], Float64[], -1.0) == 0.0
    @test_throws DomainError k_throwing([1.0, 2.0], [-0.5, 0.2], -1.0)

    # First-visit hoisting preserves exact primal and Enzyme Reverse gradients
    # across all-taken, mixed, all-skipped, and empty domains.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    k_pure = prepare(_lane_pure_typed)
    @test !occursin("_AuthoredCallCheck", string(code_expr(k_pure)))
    for n in (0, 6, 17)
        y = [0.5 + 0.15 * i for i in 1:n]
        all_pos = [0.2 + 0.05 * i for i in 1:n]
        mixed = [isodd(i) ? -0.3 : 0.2 + 0.05 * i for i in 1:n]
        all_neg = [-0.2 - 0.05 * i for i in 1:n]
        for (eta, shape) in ((all_pos, 2.3), (mixed, 2.3), (all_neg, 2.3), (all_pos, -1.0))
            ref = _lane_pure_analytic(y, eta, shape)
            @test k_pure(y, eta, shape) ≈ ref.val rtol = 1e-13
            @test ad_gradient(prepare_ad(k_pure, backend, y, eta, shape; active = :shape),
                              y, eta, shape) ≈ ref.dshape atol = 1e-11 rtol = 1e-11
            @test ad_gradient(prepare_ad(k_pure, backend, y, eta, shape; active = :eta),
                              y, eta, shape) ≈ ref.deta atol = 1e-11 rtol = 1e-11
        end
    end
end
end
