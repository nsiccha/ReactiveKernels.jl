# Derivative rules generated from one pure-math graph (src/derivative_rules.jl)
# and the generic Enzyme adapter (ext/ReactiveKernelsEnzymeExt.jl). The graph
# authors the primal and its named partials; every cut, the callable, and both
# Enzyme directions are derived from it. No derivative code is written here.
using DifferentiationInterface: AutoEnzyme, derivative, gradient
using LinearAlgebra: dot
import ChainRulesCore
using ChainRulesCore: NoTangent, ZeroTangent
import Enzyme
using Enzyme: Active, BatchDuplicated, Const, Duplicated, Forward,
    ForwardWithPrimal, Reverse
using ReactiveKernels
using ReactiveKernels: derivative_cut
using Test

module DerivativeRuleDataGraphs
using ReactiveKernels

struct Geometry
    weights::Vector{Float64}
end

# Data at both ends makes the active bits (2, 4) differ from a compressed
# two-parameter mask. No graph direction/cotangent ports exist for the data.
@kernel weighted(data::Geometry, s::Float64, x::Vector{Float64}, repeats::Int,
        s_dot::Float64, x_dot::Vector{Float64}, y_bar::Vector{Float64}) = begin
    y::Vector{Float64} = s .* x .* data.weights .* repeats
    y_dot::Vector{Float64} = (s_dot .* x .+ s .* x_dot) .* data.weights .* repeats
    s_bar::Float64 = sum(y_bar .* x .* data.weights) * repeats
    x_bar::Vector{Float64} = s .* y_bar .* data.weights .* repeats
    return y, y_dot, s_bar, x_bar
end

@kernel four_parameters(a::Float64, b::Float64, c::Float64, x::Vector{Float64},
        data::Geometry, y_bar::Float64) = begin
    y::Float64 = a * b + c * sum(x .* data.weights)
    a_bar::Float64 = y_bar * b
    b_bar::Float64 = y_bar * a
    c_bar::Float64 = y_bar * sum(x .* data.weights)
    x_bar::Vector{Float64} = y_bar .* c .* data.weights
    return y, a_bar, b_bar, c_bar, x_bar
end

@kernel fixed(data::Geometry, y_bar::Vector{Float64}) = begin
    y::Vector{Float64} = copy(data.weights)
    return y
end
@kernel fixed_forward(data::Geometry) = begin
    y::Vector{Float64} = copy(data.weights)
    y_dot::Vector{Float64} = zero(y)
    return y, y_dot
end

# A record of the kinds a fitted footprint holds: floats and indices in arrays, a
# lookup table and a count.
struct Footprint
    weights::Vector{Float64}
    index::Vector{Int32}
    lookup::Dict{Int,Int}
    count::Int
end

@kernel declared_record(x::Vector{Float64}, s::Float64, geometry,
        x_dot::Vector{Float64}, s_dot::Float64, y_bar::Float64) = begin
    y::Float64 = s * sum(x .* geometry.weights)
    y_dot::Float64 = s_dot * sum(x .* geometry.weights) + s * sum(x_dot .* geometry.weights)
    x_bar::Vector{Float64} = (y_bar * s) .* geometry.weights
    s_bar::Float64 = y_bar * sum(x .* geometry.weights)
    return y, y_dot, x_bar, s_bar
end

@kernel record_port(x::Vector{Float64}, s::Float64, geometry, y_bar::Float64) = begin
    y::Float64 = s * sum(x .* geometry.weights)
    x_bar::Vector{Float64} = (y_bar * s) .* geometry.weights
    s_bar::Float64 = y_bar * sum(x .* geometry.weights)
    geometry_bar = nothing
    return y, x_bar, s_bar, geometry_bar
end

const declared_rule = derivative_rule(declared_record; primal = :y,
    directions = (x = :x_dot, s = :s_dot, geometry = nothing), tangent = :y_dot,
    covector = :y_bar, cotangents = (x = :x_bar, s = :s_bar, geometry = nothing),
    name = :declared_record)

# A child kernel holding a plate stays its own prepared call in a lazy arm.
@kernel rule_child(x, s, geometry) = begin
    extra = plate(eachindex(x)) do i
        return 0.0 * x[i]
    end
    z = declared_rule(x, s, geometry) + sum(extra)
    return z
end
@kernel rule_parent(x, s, geometry) = begin
    y = s > 0.0 ? rule_child(x, s, geometry) : 0.0
    return y
end
end

# A wide planned body's statement (`_partition_statement_call`), with its data
# passed whole, rebuilt from bound leaves as an externalized body does, or as a
# named tuple.
const _RECORD_LOOKUP = Dict(1 => 2)
_record_whole(rule, x, s, geometry) =
    ReactiveKernels._partition_statement_call(rule, x, s, geometry) + sum(abs2, x)
_record_rebuilt(rule, x, s, weights, index, count) =
    ReactiveKernels._partition_statement_call(rule, x, s,
        DerivativeRuleDataGraphs.Footprint(weights, index, _RECORD_LOOKUP, count)) + sum(abs2, x)
_record_tuple(rule, x, s, weights, index, count) =
    ReactiveKernels._partition_statement_call(rule, x, s,
        (; weights, inner = (weights, index), count)) + sum(abs2, x)

@testset "declared data-only derivative inputs" begin
    graphs = DerivativeRuleDataGraphs
    directions = (data = nothing, s = :s_dot, x = :x_dot, repeats = nothing)
    cotangents = (data = nothing, s = :s_bar, x = :x_bar, repeats = nothing)
    rule = derivative_rule(graphs.weighted; primal = :y, directions,
        tangent = :y_dot, covector = :y_bar, cotangents, name = :weighted)
    data = graphs.Geometry([0.5, 2.0, -1.5])
    s = 1.4; x = [0.2, -0.8, 1.1]; repeats = 2
    sd = 0.3; xd = [-0.1, 0.7, 0.2]; yb = [0.4, -0.2, 0.8]
    inputs = (data, s, x, repeats)
    expected = s .* x .* data.weights .* repeats
    jvp = (sd .* x .+ s .* xd) .* data.weights .* repeats
    sb = sum(yb .* x .* data.weights) * repeats
    xb = s .* yb .* data.weights .* repeats
    data_before = copy(data.weights); x_before = copy(x)
    @test rule_inputs(rule) == (:data, :s, :x, :repeats)
    @test rule(inputs...) ≈ expected
    @test @inferred(forward_cut(rule, inputs..., sd, xd)) == (expected, jvp)
    @test @inferred(reverse_cut(rule, Val(6), inputs..., yb)) == (sb, xb)
    @test reverse_cut(rule, Val(2), inputs..., yb) == (sb,)
    @test reverse_cut(rule, Val(4), inputs..., yb) == (xb,)
    @test reverse_residuals(rule, Val(4)) == (true, true, false, true)
    primal, residuals = @inferred stage_primal(rule, Val(6), inputs...)
    @test primal == expected
    @test :data in stage_residuals(rule, Val(6))
    @test @inferred(stage_reverse(rule, Val(6), residuals, yb)) == (sb, xb)
    @test dot(yb, jvp) ≈ sb * sd + dot(xb, xd)
    for mask in (1, 7, 8, 15)
        @test_throws r"data-only" reverse_cut(rule, Val(mask), inputs..., yb)
        @test_throws r"data-only" reverse_residuals(rule, Val(mask))
        @test_throws r"data-only" stage_residuals(rule, Val(mask))
        @test_throws r"data-only" stage_primal(rule, Val(mask), inputs...)
        @test_throws r"data-only" stage_reverse(rule, Val(mask), (), yb)
    end
    @test_throws ArgumentError reverse_residuals(rule, Val(0))
    @test_throws ArgumentError reverse_residuals(rule, Val(16))
    @test_throws ArgumentError forward_cut(rule, inputs..., nothing, sd, xd, nothing)
    @test_throws r"every input" derivative_rule(graphs.weighted; primal = :y,
        directions, tangent = :y_dot, covector = :y_bar,
        cotangents = (s = :s_bar, x = :x_bar, repeats = nothing))
    @test_throws r"same data-only" derivative_rule(graphs.weighted; primal = :y,
        directions, tangent = :y_dot, covector = :y_bar,
        cotangents = (data = :s_bar, s = nothing, x = :x_bar, repeats = nothing))

    # Both adapters skip the data record entirely when making zero directions.
    fwd = Enzyme.autodiff(ForwardWithPrimal, Const(rule), Duplicated,
        Const(data), Duplicated(s, sd), Duplicated(x, xd), Const(repeats))
    @test Tuple(fwd) == (jvp, expected)
    @test only(Enzyme.autodiff(Forward, Const(rule), Duplicated,
        Const(data), Const(s), Duplicated(x, xd), Const(repeats))) ≈
        s .* xd .* data.weights .* repeats
    batch = Enzyme.autodiff(Forward, Const(rule), BatchDuplicated,
        Const(data), BatchDuplicated(s, (sd, 0.0)),
        BatchDuplicated(x, (zero(x), xd)), Const(repeats))
    @test batch[1][1] ≈ sd .* x .* data.weights .* repeats
    @test batch[1][2] ≈ s .* xd .* data.weights .* repeats
    loss(d, ss, xx, r) = sum(rule(d, ss, xx, r) .* yb)
    dx = zero(x)
    ((_, ds, _, _),) = Enzyme.autodiff(Reverse, Const(loss), Active,
        Const(data), Active(s), Duplicated(x, dx), Const(repeats))
    @test ds ≈ sb
    @test dx ≈ xb
    dxs = (zero(x), zero(x))
    ((_, dss, _, _),) = Enzyme.autodiff(Reverse, Const(loss), Active,
        Const(data), Active(s), BatchDuplicated(x, dxs), Const(repeats))
    @test collect(dss) ≈ [sb, sb]
    @test all(dx -> dx ≈ xb, dxs)
    @test_throws r"data-only input :data requires Const" Enzyme.autodiff(
        Forward, Const(rule), Duplicated, Duplicated(data, graphs.Geometry(zero(x))),
        Const(s), Const(x), Const(repeats))
    @test_throws r"data-only input :data requires Const" Enzyme.autodiff(
        Reverse, Const(loss), Active, Duplicated(data, graphs.Geometry(zero(x))),
        Active(s), Const(x), Const(repeats))

    @test ChainRulesCore.frule((NoTangent(), NoTangent(), sd, xd, ZeroTangent()),
        rule, inputs...) == (expected, jvp)
    @test ChainRulesCore.frule((NoTangent(), ZeroTangent(), ZeroTangent(), xd, NoTangent()),
        rule, inputs...)[2] ≈ s .* xd .* data.weights .* repeats
    @test_throws r"data-only input :data" ChainRulesCore.frule(
        (NoTangent(), graphs.Geometry(zero(x)), sd, xd, NoTangent()), rule, inputs...)
    cy, pullback = @inferred ChainRulesCore.rrule(rule, inputs...)
    @test cy == expected
    @test @inferred(pullback(yb)) == (NoTangent(), NoTangent(), sb, xb, NoTangent())
    @test x == x_before && data.weights == data_before
    changed = graphs.Geometry([2.0, -3.0, 0.7])
    @test rule(changed, s, x, repeats) == s .* x .* changed.weights .* repeats
    @test reverse_cut(rule, Val(4), changed, s, x, repeats, yb) ==
        (s .* yb .* changed.weights .* repeats,)
    for n in (0, 9)
        dn = graphs.Geometry(fill(0.7, n)); xn = fill(0.2, n); yn = ones(n)
        @test rule(dn, s, xn, repeats) == s .* xn .* dn.weights .* repeats
        @test reverse_cut(rule, Val(4), dn, s, xn, repeats, yn) ==
            (s .* yn .* dn.weights .* repeats,)
        dxn = zero(xn)
        Enzyme.autodiff(Reverse, Const((d, xx) -> sum(rule(d, s, xx, repeats))),
            Active, Const(dn), Duplicated(xn, dxn))
        @test dxn ≈ s .* dn.weights .* repeats
    end

    # The reported shape has four differentiable parameters and a fifth data
    # record. This independent graph guards large-rule tape inference too.
    four = derivative_rule(graphs.four_parameters; primal = :y, covector = :y_bar,
        cotangents = (a = :a_bar, b = :b_bar, c = :c_bar, x = :x_bar, data = nothing))
    dx = zero(x)
    ((da, db, dc, _, _),) = Enzyme.autodiff(Reverse, Const(four), Active,
        Active(2.0), Active(3.0), Active(4.0), Duplicated(x, dx), Const(data))
    @test [da, db, dc] ≈ [3.0, 2.0, sum(x .* data.weights)]
    @test dx ≈ 4.0 .* data.weights
    _, back = @inferred ChainRulesCore.rrule(four, 2.0, 3.0, 4.0, x, data)
    @test @inferred(back(1.0)) ==
        (NoTangent(), 3.0, 2.0, sum(x .* data.weights), 4.0 .* data.weights, NoTangent())

    fixed = derivative_rule(graphs.fixed; primal = :y, covector = :y_bar,
        cotangents = (data = nothing,))
    fy, fixed_back = ChainRulesCore.rrule(fixed, data)
    @test fy == data.weights && fy !== data.weights
    @test fixed_back(yb) == (NoTangent(), NoTangent())
    fixed_fwd = derivative_rule(graphs.fixed_forward; primal = :y,
        directions = (data = nothing,), tangent = :y_dot)
    @test forward_cut(fixed_fwd, data) == (data.weights, zero(data.weights))
    @test ChainRulesCore.frule((NoTangent(), NoTangent()), fixed_fwd, data) ==
        (data.weights, zero(data.weights))
end

@testset "a rule's data structure stays Const through a wrapped statement" begin
    # In a body of `_PARTITION_SEPARATE_MIN` or more statements. A wrapper taking
    # its operands as one tuple hid the structure's activity from Enzyme, so the
    # declared form refused it and the port form could not accumulate `nothing`
    # (snag derivativerule-r-0d7e245c). A declared rule accepts only `Const`, so
    # its exact gradients show what the annotation was.
    graphs = DerivativeRuleDataGraphs
    declared = graphs.declared_rule
    port = derivative_rule(graphs.record_port; primal = :y, covector = :y_bar,
        cotangents = (x = :x_bar, s = :s_bar, geometry = :geometry_bar), name = :record_port)
    x, xd, s, sd = [1.0, 2.0, 3.0], [0.5, -1.0, 2.0], 2.0, 0.25
    weights, index, count = [0.5, 0.25, 2.0], Int32[1, 2, 3], 3
    record = graphs.Footprint(weights, index, _RECORD_LOOKUP, count)
    shapes = ((_record_whole, (record,)), (_record_rebuilt, (weights, index, count)),
              (_record_tuple, (weights, index, count)))
    for rule in (declared, port), (body, data) in shapes
        dx = zero(x)
        result = Enzyme.autodiff(Reverse, Const(body), Active, Const(rule),
            Duplicated(x, dx), Active(s), map(Const, data)...)
        @test dx ≈ s .* weights .+ 2 .* x
        @test result[1][3] ≈ sum(x .* weights)
    end
    for (body, data) in shapes
        @test only(Enzyme.autodiff(Forward, Const(body), Duplicated, Const(declared),
            Duplicated(x, xd), Duplicated(s, sd), map(Const, data)...)) ≈
            sd * sum(x .* weights) + s * sum(xd .* weights) + 2 * dot(x, xd)
    end
    # A caller who does ask for the data's derivative is still refused.
    @test_throws r"data-only input :geometry requires Const" Enzyme.autodiff(
        Reverse, Const(_record_whole), Active, Const(declared), Const(x), Active(s),
        Duplicated(record, graphs.Footprint(zero(weights), index, _RECORD_LOOKUP, count)))
    # A statement past the wrapper's positional methods stays inline.
    many = ntuple(_ -> [1.0], ReactiveKernels._PLATE_CALL_MAX_ARGUMENTS + 1)
    @test ReactiveKernels._partition_statement_call(vcat, many...) == fill(1.0, length(many))
    # The same through a child kernel prepared for a lazy arm, on the public route.
    parent = prepare(graphs.rule_parent; have = (:x, :s, :geometry), want = :y,
                     bound = (; geometry = record))
    ad = prepare_ad(parent, AutoEnzyme(; mode = Reverse), x, s; active = :x)
    @test ad_gradient(ad, x, s) ≈ s .* weights
    # A child past those methods still forwards its operands.
    child = ReactiveKernels._KernelPreparedChild(:vcat_child, vcat, nothing)
    @test child(many...) == fill(1.0, length(many))
end

module DerivativeRuleTestGraphs
using ReactiveKernels

# Two real inputs, one primal, one named partial per input.
@kernel two_input_graph(a::Float64, b::Float64) = begin
    s::Float64 = a + b
    e::Float64 = exp(a * b)
    y::Float64 = e + log(s)
    dy_da::Float64 = b * e + 1 / s
    dy_db::Float64 = a * e + 1 / s
    return y, dy_da, dy_db
end

# A vector port: not a scalar rule.
@kernel vector_graph(v::Vector{Float64}) = begin
    y::Float64 = sum(v)
    dy_dv::Vector{Float64} = one.(v)
    return y, dy_dv
end

# One input, so the callable has exactly one cut.
@kernel one_input_graph(x::Float64) = begin
    y::Float64 = x^3
    dy_dx::Float64 = 3 * x^2
    return y, dy_dx
end

# An input named after one of the generated call's own static parameters.
@kernel name_graph(Name::Float64) = begin
    y::Float64 = Name^2
    dy::Float64 = 2 * Name
    return y, dy
end

# A rule bound as a global constant, the way a package publishes one.
const two_input = scalar_derivative_rule(
    two_input_graph; primal = :y, partials = (a = :dy_da, b = :dy_db),
    name = :two_input)

# Four real inputs: fifteen cuts, which the rule's type carries.
@kernel four_input_graph(a::Float64, b::Float64, c::Float64, d::Float64) = begin
    s::Float64 = c + log(a)
    e::Float64 = exp(s)
    y::Float64 = b * s - d - e
    dy_da::Float64 = (b - e) / a
    dy_db::Float64 = s
    dy_dc::Float64 = b - e
    dy_dd::Float64 = -1.0
    return y, dy_da, dy_db, dy_dc, dy_dd
end
const four_input = scalar_derivative_rule(four_input_graph; primal = :y,
    partials = (a = :dy_da, b = :dy_db, c = :dy_dc, d = :dy_dd), name = :four_input)
end # module

const _DRG = DerivativeRuleTestGraphs
@testset "affine logistic keeps a representable reverse derivative" begin
    lo, hi = -10.0, 10.0
    u = log(0.465 / 0.535)
    s = 0.465
    @test @inferred(rk_affine_logistic(lo, hi, u)) ≈ -0.7
    @test collect(Base.tail(derivative_cut(rk_affine_logistic,
        (true, true, true), lo, hi, u))) ≈
        [1 - s, s, (hi - lo) * s * (1 - s)]

    objective(z) = begin
        eta = -1000.0 * rk_affine_logistic(-10.0, 10.0, z)
        eta - exp(eta)
    end
    got = only(only(Enzyme.autodiff(Reverse, objective, Active, Active(u))))
    expected = (1 - exp(700.0)) * (-1000.0) *
        ((hi - lo) * s * (1 - s))
    @test isfinite(got)
    @test got ≈ expected rtol = 1e-10

    # Integer bounds, as an integer data bound of `truncated(D, lo, hi)` is:
    # the same Float64 value and partials as the equal Float64 bounds.
    @test @inferred(rk_affine_logistic(-10, 10, u)) === rk_affine_logistic(lo, hi, u)
    @test derivative_cut(rk_affine_logistic, (false, false, true), -10, 10, u) ===
        derivative_cut(rk_affine_logistic, (false, false, true), lo, hi, u)
    @test only(only(Enzyme.autodiff(Reverse, z -> rk_affine_logistic(-10, 10, z),
        Active, Active(u)))) ≈ (hi - lo) * s * (1 - s)
end

_two_input_reference(a, b) = (
    y = exp(a * b) + log(a + b),
    dy_da = b * exp(a * b) + 1 / (a + b),
    dy_db = a * exp(a * b) + 1 / (a + b),
)

@testset "scalar derivative rule: one graph, activity-selected cuts" begin
    rule = scalar_derivative_rule(
        _DRG.two_input_graph; primal = :y, partials = (a = :dy_da, b = :dy_db),
        name = :two_input)
    @test rule isa ScalarDerivativeRule
    @test sprint(show, rule) == "ScalarDerivativeRule(:two_input; inputs = (:a, :b))"

    a, b = 0.3, 0.7
    ref = _two_input_reference(a, b)
    @test rule(a, b) == ref.y
    @test_throws MethodError rule(a)
    @test derivative_cut(rule, (true, false), a, b) == (ref.y, ref.dy_da)
    @test derivative_cut(rule, (false, true), a, b) == (ref.y, ref.dy_db)
    @test derivative_cut(rule, (true, true), a, b) == (ref.y, ref.dy_da, ref.dy_db)
    @test_throws ArgumentError derivative_cut(rule, (false, false), a, b)

    # The activity pattern is a compile-time property of the call site, so the
    # selected cut is one concretely typed prepared function.
    cut_a(r, x, y) = derivative_cut(r, (true, false), x, y)
    cut_ab(r, x, y) = derivative_cut(r, (true, true), x, y)
    @test @inferred(cut_a(rule, a, b)) == (ref.y, ref.dy_da)
    @test @inferred(cut_ab(rule, a, b)) == (ref.y, ref.dy_da, ref.dy_db)
    @test @inferred(rule(a, b)) == ref.y

    # The callable keeps its graph's authored declarations (0.1.442): this
    # graph declares `a::Float64, b::Float64`, so it refuses Float32 values
    # as a `@kernel` with those arguments does. A graph declaring `::Real`
    # accepts other real types (`test_derivative_rule_multioutput.jl`).
    @test_throws MethodError rule(0.3f0, 0.7f0)
    @test_throws MethodError derivative_cut(rule, (true, false), 0.3f0, 0.7f0)

    # Every cut prunes what it does not need: the primal cut has no partial
    # recipe, and the single-partial cuts do not compute the other partial.
    spec = _DRG.two_input_graph
    primal_plan = plan(spec; have = (:a, :b), want = :y)
    a_plan = plan(spec; have = (:a, :b), want = (:y, :dy_da))
    full_plan = plan(spec; have = (:a, :b), want = (:y, :dy_da, :dy_db))
    @test length(primal_plan.recipes) < length(a_plan.recipes) <
        length(full_plan.recipes)

    one = scalar_derivative_rule(
        _DRG.one_input_graph; primal = :y, partials = (x = :dy_dx,), name = :cube)
    @test one(2.0) == 8.0
    @test derivative_cut(one, (true,), 2.0) == (8.0, 12.0)
end

@testset "scalar derivative rule: authoring errors are explicit" begin
    g = _DRG.two_input_graph
    @test_throws ArgumentError scalar_derivative_rule(
        g; primal = :y, partials = (b = :dy_db, a = :dy_da))          # order
    @test_throws ArgumentError scalar_derivative_rule(
        g; primal = :y, partials = (a = :dy_da,))                     # missing
    @test_throws ArgumentError scalar_derivative_rule(
        g; primal = :nope, partials = (a = :dy_da, b = :dy_db))       # primal
    @test_throws ArgumentError scalar_derivative_rule(
        g; primal = :y, partials = (a = :y, b = :dy_db))              # = primal
    @test_throws ArgumentError scalar_derivative_rule(
        g; primal = :y, partials = (a = :dy_da, b = :missing_port))   # partial
    @test_throws ArgumentError scalar_derivative_rule(
        _DRG.vector_graph; primal = :y, partials = (v = :dy_dv,))     # not scalar
end

@testset "generated Enzyme adapter: reverse, forward, batch, guards, DI" begin
    @test Base.get_extension(ReactiveKernels, :ReactiveKernelsEnzymeExt) !== nothing
    rule = _DRG.two_input
    a, b = 0.3, 0.7
    ref = _two_input_reference(a, b)
    ref_b(x) = _two_input_reference(x, b)

    # The rule is an immutable value whose fields are singleton operation
    # tables, so a closure capturing it is a plain value: no activity
    # annotation is needed, whether the rule is a global constant (the way a
    # package publishes one) or a captured local.
    @test isbits(rule)
    @test only(Enzyme.gradient(Reverse, x -> _DRG.two_input(x, 0.7), a)) ≈ ref.dy_da
    @test only(Enzyme.gradient(Reverse, x -> x > 0 ? _DRG.two_input(x, 0.7) : -Inf, a)) ≈
        ref.dy_da

    # Reverse: both active, one active (the other Const), nested use.
    @test collect(Enzyme.gradient(Reverse, Const(rule), a, b)) ≈ [ref.dy_da, ref.dy_db]
    @test only(Enzyme.gradient(Reverse, x -> rule(x, b), a)) ≈ ref.dy_da
    @test only(Enzyme.gradient(Reverse, x -> rule(a, x), b)) ≈ ref.dy_db
    @test only(Enzyme.gradient(Reverse, x -> rule(x, 2x), a)) ≈
        _two_input_reference(a, 2a).dy_da + 2 * _two_input_reference(a, 2a).dy_db
    # A lazily evaluated guard around the rule keeps its branch semantics.
    @test only(Enzyme.gradient(Reverse, x -> x > 0 ? rule(x, b) : -Inf, a)) ≈
        ref.dy_da
    @test only(Enzyme.gradient(Reverse, x -> x > 0 ? rule(x, b) : -Inf, -a)) == 0.0
    # An inactive call contributes nothing; a broadcast maps the rule per element.
    @test only(Enzyme.gradient(Reverse, x -> rule(0.5, b) + x, a)) ≈ 1.0
    v = [0.2, 0.3, 0.4]
    @test only(Enzyme.gradient(Reverse, w -> sum(rule.(w, b)), v)) ≈
        [ref_b(x).dy_da for x in v]
    # Non-inlined callers differentiated together, one inside a loop (the shape
    # of a guarded density plus an observation plate).
    @noinline prior_op(x) = x > 0 ? rule(x, b) : -Inf
    @noinline cell_op(x, k) = k >= 0 ? rule(x, k + 1.0) : -Inf
    ks = (1.0, 2.0, 3.0)   # a tuple: a captured Vector would need Const(density)
    density(x) = prior_op(x) + sum(cell_op(x, ks[i]) for i in eachindex(ks))
    expected = ref.dy_da + sum(_two_input_reference(a, k + 1.0).dy_da for k in ks)
    @test only(Enzyme.gradient(Reverse, density, a)) ≈ expected

    # Forward: one direction, the primal alongside, a seeded direction on both
    # inputs, and the batch width Enzyme's forward gradient uses for several
    # scalar inputs.
    fwd = Enzyme.autodiff(Forward, Const(rule), Duplicated, Duplicated(a, 1.0), Const(b))
    @test only(fwd) ≈ ref.dy_da
    with_primal = Enzyme.autodiff(ForwardWithPrimal, Const(rule), Duplicated,
                                  Duplicated(a, 1.0), Const(b))
    @test collect(with_primal) ≈ [ref.dy_da, ref.y]
    seeded = Enzyme.autodiff(Forward, Const(rule), Duplicated,
                             Duplicated(a, 1.0), Duplicated(b, 2.0))
    @test only(seeded) ≈ ref.dy_da + 2 * ref.dy_db
    batched = Enzyme.autodiff(Forward, Const(rule), BatchDuplicated,
                              BatchDuplicated(a, (1.0, 0.0)), BatchDuplicated(b, (0.0, 1.0)))
    @test collect(only(batched)) ≈ [ref.dy_da, ref.dy_db]
    @test collect(Enzyme.gradient(Forward, Const(rule), a, b)) ≈ [ref.dy_da, ref.dy_db]

    # Batch reverse (width 2): Enzyme seeds the active scalar result with one
    # Active per lane, and each lane's cotangent is its seed times the partial.
    # Cells read from and stored to memory, through a one- and a two-input rule.
    store1!(out, z) = (out[1] = rk_log1pexp(z[1]); nothing)
    z1, d1 = [a], ([0.0], [0.0])
    Enzyme.autodiff(Reverse, Const(store1!), Const,
        BatchDuplicated([0.0], ([1.0], [2.0])), BatchDuplicated(z1, d1))
    @test d1[1][1] ≈ 1 / (1 + exp(-a)) && d1[2][1] == 2 * d1[1][1]
    store2!(out, z) = (out[1] = rule(z[1], z[2]); nothing)
    z2, d2 = [a, b], ([0.0, 0.0], [0.0, 0.0])
    Enzyme.autodiff(Reverse, Const(store2!), Const,
        BatchDuplicated([0.0], ([1.0], [2.0])), BatchDuplicated(z2, d2))
    @test d2[1] ≈ [ref.dy_da, ref.dy_db] && d2[2] == 2 .* d2[1]

    # Adjoint consistency of the two generated directions on the same cut:
    # ⟨ȳ, J ẋ⟩ = ⟨Jᵀ ȳ, ẋ⟩.
    ẋ = (1.0, 2.0)
    ȳ = 1.5
    jvp = only(Enzyme.autodiff(Forward, Const(rule), Duplicated,
                               Duplicated(a, ẋ[1]), Duplicated(b, ẋ[2])))
    vjp = only(Enzyme.autodiff(Reverse, Const(rule), Active, Active(a), Active(b)))
    @test ȳ * jvp ≈ ȳ * (vjp[1] * ẋ[1] + vjp[2] * ẋ[2])
    # A call whose result is inactive still has numeric zero cotangents for
    # Active inputs (the annotation contract used by finite-CDF loops).
    inactive_vjp = only(Enzyme.autodiff(Reverse, Const(rule), Const, Active(a), Active(b)))
    @test inactive_vjp == (0.0, 0.0)

    # Through DifferentiationInterface, both modes.
    @test gradient(x -> rule(x, b), AutoEnzyme(; mode = Enzyme.Reverse), a) ≈ ref.dy_da
    @test derivative(x -> rule(x, b), AutoEnzyme(; mode = Enzyme.Forward), a) ≈ ref.dy_da
end

module DerivativeRuleVectorGraphs
using ReactiveKernels
# One graph with authored JVP and VJP branches (the manual-rule design example).
@kernel matvec_rule(
        A::Matrix{Float64}, x::Vector{Float64},
        A_dot::Matrix{Float64}, x_dot::Vector{Float64},
        y_bar::Vector{Float64}) = begin
    y::Vector{Float64} = A * x
    A_direction::Vector{Float64} = A_dot * x
    x_direction::Vector{Float64} = A * x_dot
    y_dot::Vector{Float64} = A_direction + x_direction
    A_bar::Matrix{Float64} = y_bar * transpose(x)
    x_bar::Vector{Float64} = transpose(A) * y_bar
    return y, y_dot, A_bar, x_bar
end
# Reverse branch only.
@kernel scale_rule(s::Float64, v::Vector{Float64}, y_bar::Vector{Float64}) = begin
    y::Vector{Float64} = s .* v
    s_bar::Float64 = sum(y_bar .* v)
    v_bar::Vector{Float64} = s .* y_bar
    return y, s_bar, v_bar
end
# The VJP reads the primal output: the staged residual is y, not x.
@kernel softmax_rule(x::Vector{Float64}, y_bar::Vector{Float64}) = begin
    e::Vector{Float64} = exp.(x .- maximum(x))
    y::Vector{Float64} = e ./ sum(e)
    x_bar::Vector{Float64} = y .* (y_bar .- sum(y_bar .* y))
    return y, x_bar
end
# A shared exp/log residual: both cotangents read the weights w.
@kernel logsumexp_rule(a::Vector{Float64}, x::Vector{Float64}, y_bar::Float64) = begin
    e::Vector{Float64} = exp.(a .* x)
    s::Float64 = sum(e)
    y::Float64 = log(s)
    w::Vector{Float64} = e ./ s
    a_bar::Vector{Float64} = y_bar .* w .* x
    x_bar::Vector{Float64} = y_bar .* w .* a
    return y, a_bar, x_bar
end
# An ODE right-hand side: `t` is a port the mathematics does not use, so its
# authored cotangent is a covector-independent constant.
@kernel decay_rhs(u::Vector{Float64}, p::Vector{Float64}, t::Float64,
        du_bar::Vector{Float64}) = begin
    du::Vector{Float64} = -p .* u
    u_bar::Vector{Float64} = -p .* du_bar
    p_bar::Vector{Float64} = -u .* du_bar
    t_bar::Float64 = 0.0
    return du, u_bar, p_bar, t_bar
end
# Ports named after the generated cuts' own static parameters (K, M, N) and
# arguments (rule), plus a colliding intermediate (args).
@kernel colliding_graph(K::Float64, M::Float64, N::Float64,
        K_dot::Float64, M_dot::Float64, N_dot::Float64,
        rule::Float64) = begin
    args::Float64 = K * M
    y::Float64 = args + N
    y_dot::Float64 = K_dot * M + K * M_dot + N_dot
    K_bar::Float64 = rule * M
    M_bar::Float64 = rule * K
    N_bar::Float64 = rule
    return y, y_dot, K_bar, M_bar, N_bar
end
end # module

const _DRV = DerivativeRuleVectorGraphs

@testset "generated Enzyme adapter: every activity pattern of a four-input rule" begin
    # The reverse adapter selects the cut from the annotation types. Selected
    # from a tuple of Bool, the cut of a rule this size was not resolved
    # wherever the first input was inactive, and the reverse pass ended in
    # "fatal error in type inference (type bound)".
    rule = _DRG.four_input
    values = (0.5, 2.0, 0.3, 0.1)
    s = values[3] + log(values[1])
    e = exp(s)
    partials = ((values[2] - e) / values[1], s, values[2] - e, -1.0)
    @test rule(values...) ≈ values[2] * s - values[4] - e
    for mask in 1:15
        active = ntuple(i -> (mask >> (i - 1)) & 1 == 1, 4)
        args = ntuple(i -> active[i] ? Active(values[i]) : Const(values[i]), 4)
        got = only(Enzyme.autodiff(Reverse, Const(rule), Active, args...))
        for i in 1:4
            if active[i]
                @test got[i] ≈ partials[i]
            else
                @test got[i] === nothing
            end
        end
        tangents = ntuple(i -> active[i] ? Duplicated(values[i], 1.0) : Const(values[i]), 4)
        @test only(Enzyme.autodiff(Forward, Const(rule), Duplicated, tangents...)) ≈
            sum(partials[i] for i in 1:4 if active[i])
    end
    # The shape a law has: the rule inside a function of one later input.
    @test only(Enzyme.gradient(Reverse, x -> _DRG.four_input(0.5, 2.0, x, 0.1), 0.3)) ≈
        partials[3]
    @test only(Enzyme.gradient(Reverse, x -> _DRG.four_input(0.5, x, 0.3, 0.1), 2.0)) ≈
        partials[2]
    # A constant result still has numeric zero cotangents for Active inputs.
    @test only(Enzyme.autodiff(Reverse, Const(rule), Const, Const(0.5), Active(2.0),
        Active(0.3), Const(0.1))) == (nothing, 0.0, 0.0, nothing)
end

@testset "vector derivative rule: one graph, authored forward and reverse branches" begin
    matvec = derivative_rule(_DRV.matvec_rule; primal = :y,
        directions = (A = :A_dot, x = :x_dot), tangent = :y_dot,
        covector = :y_bar, cotangents = (A = :A_bar, x = :x_bar), name = :matvec)
    @test matvec isa DerivativeRule
    @test has_forward_branch(matvec) && has_reverse_branch(matvec)
    @test sprint(show, matvec) ==
        "DerivativeRule(:matvec; inputs = (:A, :x), branches = forward+reverse)"
    A = [1.0 2.0; 3.0 4.0]; x = [0.5, -1.0]
    A_dot = [0.1 -0.2; 0.3 0.4]; x_dot = [-0.7, 0.2]; y_bar = [1.2, -0.4]
    @test matvec(A, x) == A * x
    y, y_dot = forward_cut(matvec, A, x, A_dot, x_dot)
    @test y == A * x && y_dot == A_dot * x + A * x_dot
    # Activity selects both the executed cotangents and the retained inputs:
    # A_bar reads x only, x_bar reads A only.
    @test reverse_residuals(matvec, Val(1)) == (false, true)
    @test reverse_residuals(matvec, Val(2)) == (true, false)
    @test reverse_residuals(matvec, Val(3)) == (true, true)
    @test reverse_cut(matvec, Val(1), nothing, x, y_bar) == (y_bar * transpose(x),)
    @test reverse_cut(matvec, Val(2), A, nothing, y_bar) == (transpose(A) * y_bar,)
    A_bar, x_bar = reverse_cut(matvec, Val(3), A, x, y_bar)
    @test A_bar == y_bar * transpose(x) && x_bar == transpose(A) * y_bar
    # Adjoint consistency of the two authored branches.
    @test dot(y_bar, y_dot) ≈ dot(A_bar, A_dot) + dot(x_bar, x_dot)
    cut3(r, A, x, yb) = reverse_cut(r, Val(3), A, x, yb)
    @test @inferred(cut3(matvec, A, x, y_bar)) == (A_bar, x_bar)
    @test @inferred(forward_cut(matvec, A, x, A_dot, x_dot)) == (y, y_dot)
    # Cuts prune: the primal plan has one recipe, the forward plan adds the
    # JVP recipes only, an x-only reverse plan has the x_bar recipe only.
    spec = _DRV.matvec_rule
    @test length(plan(spec; have = (:A, :x), want = :y).recipes) == 1
    @test length(plan(spec; have = (:A, :x, :y_bar), want = :x_bar).recipes) == 1
    @test length(plan(spec; have = (:A, :x, :A_dot, :x_dot), want = (:y, :y_dot)).recipes) == 4

    scale = derivative_rule(_DRV.scale_rule; primal = :y,
        covector = :y_bar, cotangents = (s = :s_bar, v = :v_bar), name = :scale)
    @test !has_forward_branch(scale) && has_reverse_branch(scale)
    @test scale(2.0, x) == 2.0 .* x
    @test reverse_cut(scale, Val(3), 2.0, x, y_bar) == (sum(y_bar .* x), 2.0 .* y_bar)
    @test reverse_residuals(scale, Val(1)) == (false, true)
    @test_throws ArgumentError forward_cut(scale, 2.0, x, 1.0, x)
    @test_throws ArgumentError reverse_cut(scale, Val(3), 2.0, x)
end

@testset "vector derivative rule: authoring errors are explicit" begin
    g = _DRV.matvec_rule
    @test_throws ArgumentError derivative_rule(g; primal = :y)                              # no branch
    @test_throws ArgumentError derivative_rule(g; primal = :nope, covector = :y_bar,
        cotangents = (A = :A_bar, x = :x_bar))                                              # primal
    @test_throws ArgumentError derivative_rule(g; primal = :y, directions = (A = :A_dot, x = :x_dot))  # no tangent
    @test_throws ArgumentError derivative_rule(g; primal = :y, covector = :y_bar,
        cotangents = (x = :x_bar, A = :A_bar))                                              # order
    @test_throws ArgumentError derivative_rule(g; primal = :y, covector = :y_bar,
        cotangents = (A = :A_bar,))                                                         # missing
    @test_throws ArgumentError derivative_rule(g; primal = :y, covector = :nope,
        cotangents = (A = :A_bar, x = :x_bar))                                              # covector
    @test_throws ArgumentError derivative_rule(g; primal = :y, directions = (A = :A_dot, x = :x_dot),
        tangent = :y)                                                                       # tangent = primal
    @test_throws ArgumentError derivative_rule(g; primal = :y, directions = (A = :A_dot, x = :A_dot),
        tangent = :y_dot)                                                                   # duplicate direction
end

@testset "generated Enzyme adapter for vector rules: reverse, forward, batch, DI" begin
    matvec = derivative_rule(_DRV.matvec_rule; primal = :y,
        directions = (A = :A_dot, x = :x_dot), tangent = :y_dot,
        covector = :y_bar, cotangents = (A = :A_bar, x = :x_bar), name = :matvec)
    scale = derivative_rule(_DRV.scale_rule; primal = :y,
        covector = :y_bar, cotangents = (s = :s_bar, v = :v_bar), name = :scale)
    A = [1.0 2.0; 3.0 4.0]; x = [0.5, -1.0]; w = [1.2, -0.4]
    A_dot = [0.1 -0.2; 0.3 0.4]; x_dot = [-0.7, 0.2]
    # Closures below capture arrays (A, w), so they are Const for Enzyme as usual.
    loss(A, x) = sum(matvec(A, x) .* w)
    gA, gx = Enzyme.gradient(Reverse, Const(loss), A, x)
    @test gA ≈ w * transpose(x)
    @test gx ≈ transpose(A) * w
    # One active array input: only its cotangent is computed and returned.
    @test only(Enzyme.gradient(Reverse, Const(xx -> sum(matvec(A, xx) .* w)), x)) ≈ transpose(A) * w
    @test only(Enzyme.gradient(Reverse, Const(AA -> sum(matvec(AA, x) .* w)), A)) ≈ w * transpose(x)
    # Mixed scalar (Active) and array (Duplicated) inputs, reverse branch only.
    loss2(s, v) = sum(scale(s, v) .* w)
    gs, gv = Enzyme.gradient(Reverse, Const(loss2), 2.0, x)
    @test gs ≈ sum(w .* x)
    @test gv ≈ 2.0 .* w
    # Nested use inside a larger differentiated function.
    outer(xx) = sum(matvec(A, xx) .^ 2) + sum(scale(3.0, xx))
    @test only(Enzyme.gradient(Reverse, Const(outer), x)) ≈ 2 .* (transpose(A) * (A * x)) .+ 3.0
    # Array-valued result with a batched covector (Jacobian by reverse lanes).
    @test only(Enzyme.jacobian(Reverse, Const(xx -> matvec(A, xx)), x)) ≈ A
    # Scalar result, batch width 2: one Active seed per lane.
    lse = derivative_rule(_DRV.logsumexp_rule; primal = :y, covector = :y_bar,
        cotangents = (a = :a_bar, x = :x_bar), name = :logsumexp)
    store_lse!(out, aa, xx) = (out[1] = lse(aa, xx); nothing)
    la = [0.4, -0.7]; da = (zero(la), zero(la))
    Enzyme.autodiff(Reverse, Const(store_lse!), Const,
        BatchDuplicated([0.0], ([1.0], [2.0])), BatchDuplicated(la, da), Const(x))
    softmax_ax = exp.(la .* x) ./ sum(exp.(la .* x))
    @test da[1] ≈ softmax_ax .* x && da[2] ≈ 2 .* da[1]
    # Forward: directions on both inputs, one input, and batch lanes.
    fwd = Enzyme.autodiff(Forward, Const(matvec), Duplicated, Duplicated(A, A_dot), Duplicated(x, x_dot))
    @test only(fwd) ≈ A_dot * x + A * x_dot
    fwd_x = Enzyme.autodiff(Forward, Const(matvec), Duplicated, Const(A), Duplicated(x, x_dot))
    @test only(fwd_x) ≈ A * x_dot
    with_primal = Enzyme.autodiff(ForwardWithPrimal, Const(matvec), Duplicated, Duplicated(A, A_dot), Const(x))
    @test with_primal[1] ≈ A_dot * x && with_primal[2] ≈ A * x
    batched = Enzyme.autodiff(Forward, Const(matvec), BatchDuplicated,
                              BatchDuplicated(A, (A_dot, zero(A))), BatchDuplicated(x, (zero(x), x_dot)))
    @test only(batched)[1] ≈ A_dot * x && only(batched)[2] ≈ A * x_dot
    @test only(Enzyme.jacobian(Forward, Const(xx -> matvec(A, xx)), x)) ≈ A
    # No forward branch: explicit refusal.
    @test_throws ArgumentError Enzyme.autodiff(Forward, Const(scale), Duplicated, Const(2.0), Duplicated(x, x_dot))
    # Through DifferentiationInterface (Const function annotation, as RK's own AD tests use).
    backend = AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const)
    @test gradient(xx -> sum(matvec(A, xx) .* w), backend, x) ≈ transpose(A) * w
end

@kernel known_result_math(x::Float64, y_bar::Float64) = begin
    y::Float64 = x * x
    x_bar::Float64 = 2x * y_bar
    return y, x_bar
end
# `_promote_op` of a rule returns the result type inferred when the rule was built. On
# Julia 1.14 it did not recognise the argument types and inferred the call again.
@testset "vector derivative rule: its known result type needs no query" begin
    rule = derivative_rule(known_result_math; primal = :y, covector = :y_bar,
        cotangents = (; x = :x_bar), name = :known_result)
    @test ReactiveKernels._promote_op(rule, Float64) === Float64
    asks(T) = occursin("_return_type",
        string(only(code_lowered(ReactiveKernels._promote_op, Tuple{typeof(rule),Core.Typeof(T)})).code))
    @test !asks(Float64)
    @test asks(Float32)
end

# A lazy array that holds a number beside an array.
struct Scaled{A} <: AbstractVector{Float64}
    factor::Float64
    array::A
end
Base.size(x::Scaled) = size(x.array)
Base.@propagate_inbounds Base.getindex(x::Scaled, i::Int) = x.factor * x.array[i]

@testset "generated Enzyme adapter for vector rules: every annotation of an array" begin
    # Three times the derivative of the formula, so that Enzyme's own would show.
    calls = Ref(0)
    counted(x) = (calls[] += 1; x)
    @kernel tripled_graph(x::AbstractVector{Float64}, a::Float64, xdot::Vector{Float64}, adot::Float64, ybar::Vector{Float64}) = begin
        y::Vector{Float64} = a .* counted(x)
        ydot::Vector{Float64} = 3 .* (adot .* x .+ a .* xdot)
        xbar::Vector{Float64} = 3 .* a .* ybar
        abar::Float64 = 3 * sum(ybar .* x)
        return y, ydot, xbar, abar
    end
    tripled = derivative_rule(tripled_graph; primal = :y, directions = (x = :xdot, a = :adot), tangent = :ydot,
        covector = :ybar, cotangents = (x = :xbar, a = :abar), name = :tripled)
    q = [1.0, 0.5, 2.0]
    total(q, a) = sum(tripled(q, a))
    # The rule reads an array that was written before it: 3 * a * 4q, and 3 * sum(2 .* q .^ 2).
    filled(y, q, a) = (y .= 2 .* q .^ 2; total(y, a))
    g = zeros(3)
    ((_, _, da),) = Enzyme.autodiff(Reverse, Const(filled), Active, Duplicated(zeros(3), zeros(3)), Duplicated(q, g), Active(0.5))
    @test g ≈ 6 .* q && da ≈ 6 * sum(abs2, q)
    # Enzyme may skip that write for an array that is marked as only written, so there the rule is
    # refused before it runs, whether or not another argument has a derivative.
    stored(out, q, a) = (out[] = total(q, a); nothing)
    calls[] = 0
    for a in (Active(0.5), Const(0.5))
        @test_throws r"input :x is a `DuplicatedNoNeed`.* use `Duplicated`" Enzyme.autodiff(Reverse, Const(total), Active, Enzyme.DuplicatedNoNeed(q, zeros(3)), a)
    end
    @test_throws r"input :x is a `BatchDuplicatedNoNeed`.* use `BatchDuplicated`" Enzyme.autodiff(Reverse, Const(stored), Const,
        BatchDuplicated(Ref(0.0), (Ref(1.0), Ref(2.0))), Enzyme.BatchDuplicatedNoNeed(q, (zeros(3), zeros(3))), Const(0.5))
    @test calls[] == 0
    # Without a derivative through the rule, and in forward mode, nothing is refused.
    g = zeros(3)
    Enzyme.autodiff(Reverse, Const((q, a) -> (total(q, a); 1.0)), Active, Enzyme.DuplicatedNoNeed(q, g), Active(0.5))
    @test iszero(g)
    @test only(Enzyme.autodiff(Forward, Const(total), Enzyme.DuplicatedNoNeed(q, [1.0, 0.0, 0.0]), Const(0.5))) ≈ 1.5
    # A number beside an array has no place for its part: refused before the rule runs. (With
    # two directions at once, Enzyme 0.13.242 itself stops on such an argument.)
    lazy(q) = sum(tripled(Scaled(q[1], q), 0.5))
    calls[] = 0
    @test_throws r"input :x is a `Scaled` .*give the rule an array of its own" Enzyme.autodiff(Reverse, Const(lazy), Active, Duplicated(q, zeros(3)))
    @test calls[] == 0
    g = zeros(3)
    Enzyme.autodiff(Reverse, Const(q -> sum(tripled(copy(Scaled(q[1], q)), 0.5))), Active, Duplicated(q, g))
    @test g ≈ [1.5 + 1.5 * sum(q), 1.5, 1.5]
end

@testset "vector derivative rule: bare-type callees stay inferable" begin
    # `UnitRange(h1, n)` has two bare-port arguments, so it lowers to the
    # `UnionAll` itself in the operation table. A generated cut body calling
    # that abstract-typed table entry infers `Any`, which Enzyme's
    # shadow-only forward check refuses; the generator routes such calls
    # through an inferable singleton instead.
    @kernel typecall_graph(E::Matrix{Float64}, E_dot::Matrix{Float64}) = begin
        n::Int = size(E, 1)
        h::Int = div(n, 2)
        h1::Int = h + 1
        r1::UnitRange{Int} = UnitRange(1, h)
        r2::UnitRange{Int} = UnitRange(h1, n)
        y::Matrix{Float64} = E[r1, r2]
        y_dot::Matrix{Float64} = E_dot[r1, r2]
        return y, y_dot
    end
    rule = derivative_rule(typecall_graph; primal = :y,
        directions = (E = :E_dot,), tangent = :y_dot, name = :typecall)
    @test has_forward_branch(rule) && !has_reverse_branch(rule)
    E = [i + 0.1 * j for i in 1:4, j in 1:4]
    Ed = [0.01 * (i - j) for i in 1:4, j in 1:4]
    @test rule(E) == E[1:2, 3:4]
    @test !any(op -> op isa Type, rule.forward_ops)
    @test @inferred(forward_cut(rule, E, Ed)) == (E[1:2, 3:4], Ed[1:2, 3:4])
    fwd = Enzyme.autodiff(Forward, Const(rule), Duplicated, Duplicated(E, Ed))
    @test only(fwd) ≈ Ed[1:2, 3:4]
    with_primal = Enzyme.autodiff(ForwardWithPrimal, Const(rule), Duplicated,
        Duplicated(E, Ed))
    @test with_primal[1] ≈ Ed[1:2, 3:4] && with_primal[2] ≈ E[1:2, 3:4]
    @test_throws ArgumentError reverse_cut(rule, Val(1), E, Ed)
end

@testset "vector derivative rule: residual compaction (cross-stage liveness)" begin
    sm = derivative_rule(_DRV.softmax_rule; primal = :y, covector = :y_bar,
        cotangents = (x = :x_bar,), name = :softmax)
    x = [0.3, -1.2, 2.0]; ȳ = [0.5, -0.25, 1.0]
    softmax(v) = exp.(v) ./ sum(exp.(v))
    # The recompute form reads x; the staged form retains the primal output.
    @test reverse_residuals(sm, Val(1)) == (true,)
    @test stage_residuals(sm, Val(1)) == (:y,)
    y, residuals = stage_primal(sm, Val(1), x)
    @test y ≈ softmax(x) && residuals[1] === y
    @test stage_reverse(sm, Val(1), residuals, ȳ) == reverse_cut(sm, Val(1), x, ȳ)
    # Cut sizes, read off the encoded bodies' computing steps (a declaration or
    # an authored check computes nothing): the recompute form rebuilds e and y
    # from x (3 statements), the staged reverse stage is the VJP statement only.
    reverse_specs, staged_specs = typeof(sm).parameters[6], typeof(sm).parameters[7]
    computing(body) = count(step -> step[1] !== nothing && step[2] isa Integer, body)
    @test computing(reverse_specs[1][2]) == 3 && computing(staged_specs[1][2][2]) == 1

    lse = derivative_rule(_DRV.logsumexp_rule; primal = :y, covector = :y_bar,
        cotangents = (a = :a_bar, x = :x_bar), name = :logsumexp)
    a = [0.4, -0.7, 1.1]; z = [1.0, 0.5, -2.0]
    # Inputs first in signature order, then the shared intermediate.
    @test stage_residuals(lse, Val(3)) == (:a, :x, :w)
    @test stage_residuals(lse, Val(1)) == (:x, :w)
    @test stage_residuals(lse, Val(2)) == (:a, :w)
    for mask in 1:3
        y, residuals = stage_primal(lse, Val(mask), a, z)
        @test y ≈ log(sum(exp.(a .* z)))
        @test all(stage_reverse(lse, Val(mask), residuals, 0.7) .≈
                  reverse_cut(lse, Val(mask), a, z, 0.7))
    end
    staged3(r, a, z) = stage_primal(r, Val(3), a, z)
    @test @inferred(staged3(lse, a, z))[1] isa Float64
    @test_throws ArgumentError stage_primal(lse, Val(4), a, z)
    @test_throws ArgumentError stage_primal(lse, Val(3), a)
    @test_throws ArgumentError stage_reverse(lse, Val(3), (a,), 0.7)
    @test_throws ArgumentError stage_residuals(lse, Val(0))
    # A rule without a reverse branch has no staged cuts.
    @kernel double_graph(v::Vector{Float64}, v_dot::Vector{Float64}) = begin
        y::Vector{Float64} = 2 .* v
        y_dot::Vector{Float64} = 2 .* v_dot
        return y, y_dot
    end
    double = derivative_rule(double_graph; primal = :y,
        directions = (v = :v_dot,), tangent = :y_dot, name = :double)
    @test_throws ArgumentError stage_primal(double, Val(1), x)
    @test_throws ArgumentError stage_residuals(double, Val(1))

    # Enzyme stages through the compacted cuts.
    w = [1.2, -0.4, 0.3]
    ysm = softmax(x)
    @test only(Enzyme.gradient(Reverse, Const(v -> sum(sm(v) .* w)), x)) ≈
        ysm .* (w .- sum(w .* ysm))
    weights = exp.(a .* z) ./ sum(exp.(a .* z))
    ga, gz = Enzyme.gradient(Reverse, Const((aa, zz) -> lse(aa, zz)), a, z)
    @test ga ≈ weights .* z && gz ≈ weights .* a
    @test only(Enzyme.gradient(Reverse, Const(zz -> lse(a, zz)), z)) ≈ weights .* a

    # A covector-independent cotangent (the authored zero for `t`) is retained
    # from the primal stage and returned by the reverse stage as it is.
    decay = derivative_rule(_DRV.decay_rhs; primal = :du, covector = :du_bar,
        cotangents = (u = :u_bar, p = :p_bar, t = :t_bar), name = :decay)
    u = [1.0, 2.0]; pp = [0.5, 1.5]; λ = [0.3, -0.8]
    @test :t_bar in stage_residuals(decay, Val(7))
    @test stage_residuals(decay, Val(3)) == (:u, :p)
    for mask in 1:7
        _, residuals = stage_primal(decay, Val(mask), u, pp, 0.4)
        @test stage_reverse(decay, Val(mask), residuals, λ) ==
            reverse_cut(decay, Val(mask), u, pp, 0.4, λ)
    end
end

@testset "generated ChainRules adapter: scalar and vector rules" begin
    @test Base.get_extension(ReactiveKernels, :ReactiveKernelsChainRulesCoreExt) !== nothing
    a, b = 0.3, 0.7
    ref = _two_input_reference(a, b)
    y, pullback = ChainRulesCore.rrule(_DRG.two_input, a, b)
    @test y == ref.y
    @test collect(pullback(1.5)[2:3]) ≈ [1.5 * ref.dy_da, 1.5 * ref.dy_db]
    @test pullback(1.5)[1] === NoTangent()
    @test collect(ChainRulesCore.frule((NoTangent(), 1.0, 2.0), _DRG.two_input, a, b)) ≈
        [ref.y, ref.dy_da + 2 * ref.dy_db]
    @test ChainRulesCore.frule((NoTangent(), ZeroTangent(), 2.0), _DRG.two_input, a, b)[2] ≈ 2 * ref.dy_db

    matvec = derivative_rule(_DRV.matvec_rule; primal = :y,
        directions = (A = :A_dot, x = :x_dot), tangent = :y_dot,
        covector = :y_bar, cotangents = (A = :A_bar, x = :x_bar), name = :matvec)
    scale = derivative_rule(_DRV.scale_rule; primal = :y,
        covector = :y_bar, cotangents = (s = :s_bar, v = :v_bar), name = :scale)
    A = [1.0 2.0; 3.0 4.0]; x = [0.5, -1.0]
    A_dot = [0.1 -0.2; 0.3 0.4]; x_dot = [-0.7, 0.2]; y_bar = [1.2, -0.4]
    y, pullback = ChainRulesCore.rrule(matvec, A, x)
    @test y == A * x
    @test pullback.residuals == (A, x)
    cot = pullback(y_bar)
    @test cot[1] === NoTangent() && cot[2] == y_bar * transpose(x) && cot[3] == transpose(A) * y_bar
    fy, fẏ = ChainRulesCore.frule((NoTangent(), A_dot, x_dot), matvec, A, x)
    @test fy == A * x && fẏ == A_dot * x + A * x_dot
    @test ChainRulesCore.frule((NoTangent(), ZeroTangent(), x_dot), matvec, A, x)[2] == A * x_dot
    @test_throws ArgumentError ChainRulesCore.frule((NoTangent(), 1.0, x_dot), scale, 2.0, x)
    sy, spullback = ChainRulesCore.rrule(scale, 2.0, x)
    @test sy == 2.0 .* x
    @test spullback(y_bar)[2] ≈ sum(y_bar .* x) && spullback(y_bar)[3] == 2.0 .* y_bar
    # Staged residuals: the softmax pullback holds the primal output, not x.
    sm = derivative_rule(_DRV.softmax_rule; primal = :y, covector = :y_bar,
        cotangents = (x = :x_bar,), name = :softmax)
    v = [0.3, -1.2, 2.0]; v̄ = [0.5, -0.25, 1.0]
    my, mpullback = ChainRulesCore.rrule(sm, v)
    @test mpullback.residuals == (my,)
    @test mpullback(v̄)[2] == only(reverse_cut(sm, Val(1), v, v̄))
end

@testset "derivative rule: colliding port names stay hygienic" begin
    collide = derivative_rule(_DRV.colliding_graph; primal = :y,
        directions = (K = :K_dot, M = :M_dot, N = :N_dot), tangent = :y_dot,
        covector = :rule, cotangents = (K = :K_bar, M = :M_bar, N = :N_bar),
        name = :collide)
    K, M, N = 2.0, 3.0, 5.0
    Kd, Md, Nd = 0.5, -0.25, 1.5
    yb = 1.2
    @test collide(K, M, N) == K * M + N
    y, y_dot = forward_cut(collide, K, M, N, Kd, Md, Nd)
    @test y == K * M + N && y_dot == Kd * M + K * Md + Nd
    expected = (yb * M, yb * K, yb)
    for mask in 1:7
        want = Tuple(x for (i, x) in enumerate(expected) if (mask >> (i - 1)) & 1 == 1)
        @test reverse_cut(collide, Val(mask), K, M, N, yb) == want
        _, residuals = stage_primal(collide, Val(mask), K, M, N)
        @test stage_reverse(collide, Val(mask), residuals, yb) == want
    end
    gK, gM, gN = Enzyme.gradient(Reverse, Const((k, m, n) -> collide(k, m, n)), K, M, N)
    @test gK ≈ M && gM ≈ K && gN ≈ 1.0

    named = scalar_derivative_rule(_DRG.name_graph; primal = :y,
        partials = (Name = :dy,), name = :named)
    @test named(3.0) == 9.0
    @test derivative_cut(named, (true,), 3.0) == (9.0, 6.0)
    @test only(Enzyme.gradient(Reverse, Const(t -> named(t)), 3.0)) ≈ 6.0
end

@testset "vector derivative rule: scalar result, Active scalar input, four inputs" begin
    # A rule's type carries every activity-mask cut, so with four inputs it is
    # large enough that inference skips constant propagation through the
    # adapter. The adapter reads the activity mask off the annotation types;
    # a value-level mask left `augmented_primal` returning a Union of tapes,
    # and Enzyme compiled `reverse` against the `nothing` tape (an
    # Active-return mismatch, or `Unreachable reached` at the call).
    @kernel lsq_graph(A::Matrix{Float64}, x::Vector{Float64}, s::Float64,
            b::Vector{Float64}, v_bar::Float64) = begin
        r::Vector{Float64} = b .- A * x
        ss::Float64 = dot(r, r)
        v::Float64 = ss / (s * s)
        w::Float64 = 2.0 * v_bar / (s * s)
        A_bar::Matrix{Float64} = (r .* (0.0 - w)) * transpose(x)
        x_bar::Vector{Float64} = (transpose(A) * r) .* (0.0 - w)
        s_bar::Float64 = v_bar * (-2.0 * ss / (s * s * s))
        b_bar::Vector{Float64} = r .* w
        return v, A_bar, x_bar, s_bar, b_bar
    end
    lsq = derivative_rule(lsq_graph; primal = :v, covector = :v_bar,
        cotangents = (A = :A_bar, x = :x_bar, s = :s_bar, b = :b_bar), name = :lsq)
    oracle(A, x, s, b) = sum(abs2, b - A * x) / s^2
    fd(f, z; h = 1e-6) = [(f(z .+ h .* (eachindex(z) .== i)) -
        f(z .- h .* (eachindex(z) .== i))) / 2h for i in eachindex(z)]
    A = [1.0 0.5; -0.3 2.0; 0.7 -1.1]
    x = [0.8, -0.6]
    s = 1.3
    b = [0.2, -0.4, 1.3]
    @test lsq(A, x, s, b) ≈ oracle(A, x, s, b)

    # Nested in a larger function: Duplicated array and Active scalar inputs.
    u = [0.3, 0.8, -0.6]
    f(u, A, b) = lsq(A, [view(u, 2:3);], exp(u[1]), b) + u[1]
    g = zero(u)
    Enzyme.autodiff(Reverse, Const(f), Active, Duplicated(u, g), Const(A), Const(b))
    @test g ≈ fd(z -> oracle(A, z[2:3], exp(z[1]), b) + z[1], u) rtol = 1e-6

    # Every input active, called directly.
    dA, dx, db = zero(A), zero(x), zero(b)
    ((_, _, ds, _),) = Enzyme.autodiff(Reverse, Const(lsq), Active,
        Duplicated(A, dA), Duplicated(x, dx), Active(s), Duplicated(b, db))
    @test vec(dA) ≈ fd(z -> oracle(reshape(z, size(A)), x, s, b), vec(A)) rtol = 1e-6
    @test dx ≈ fd(z -> oracle(A, z, s, b), x) rtol = 1e-6
    @test ds ≈ only(fd(z -> oracle(A, x, only(z), b), [s])) rtol = 1e-6
    @test db ≈ fd(z -> oracle(A, x, s, z), b) rtol = 1e-6

    # Batch width 2: one Active seed per lane, and the Active scalar input
    # (a cell loaded from memory) takes one cotangent per lane.
    store!(out, z, A, x, b) = (out[1] = lsq(A, x, z[1], b); nothing)
    zs, dzs = [s], ([0.0], [0.0])
    Enzyme.autodiff(Reverse, Const(store!), Const, BatchDuplicated([0.0], ([1.0], [2.0])),
        BatchDuplicated(zs, dzs), Const(A), Const(x), Const(b))
    @test dzs[1][1] ≈ ds && dzs[2][1] ≈ 2ds

    # A constant result still returns a numeric zero for an Active input.
    ((_, _, ds0, _),) = Enzyme.autodiff(Reverse, Const(lsq), Const,
        Const(A), Const(x), Active(s), Const(b))
    @test ds0 == 0.0
end

@testset "generated Enzyme adapters: each derivative has its annotation's type" begin
    # A graph may accept any real input while declaring its partials Float64.
    # Enzyme requires the cotangent of an Active input to have that input's
    # type, and a forward tangent to have the primal's. The adapters compute
    # in the partial's type and convert the result once.
    @kernel narrow_graph(x::Real, b::Real) = begin
        y::Real = x * x * b
        dy_dx::Float64 = 2 * x * b
        dy_db::Float64 = x * x
        return y, dy_dx, dy_db
    end
    narrow = scalar_derivative_rule(narrow_graph; primal = :y,
        partials = (x = :dy_dx, b = :dy_db), name = :narrow)
    x, b = 1.5f0, 0.75f0
    y, dy_dx, dy_db = derivative_cut(narrow, (true, true), x, b)
    @test y isa Float32 && dy_dx isa Float64 && dy_db isa Float64

    # Reverse: a Float32 result, Float32 inputs, Float64 partials.
    @test Enzyme.autodiff(Reverse, Const(narrow), Active, Active(x), Const(b))[1] ===
        (Float32(dy_dx), nothing)
    @test Enzyme.autodiff(Reverse, Const(narrow), Active, Active(x), Active(b))[1] ===
        (Float32(dy_dx), Float32(dy_db))
    # Mixed inputs: the Float64 result's seed reaches each input in its type.
    mixed = derivative_cut(narrow, (true, true), x, Float64(b))
    @test Enzyme.autodiff(Reverse, Const(narrow), Active, Active(x),
        Active(Float64(b)))[1] === (Float32(mixed[2]), mixed[3])
    # Inside a function whose own argument is Float32.
    @test only(Enzyme.gradient(Reverse, z -> narrow(z, b), x)) === Float32(dy_dx)
    # A vector-protocol rule's Active Float32 input, Float64 cotangent port.
    @kernel square_graph(s::Real, y_bar::Float64) = begin
        y::Float64 = s * s
        s_bar::Float64 = 2 * s * y_bar
        return y, s_bar
    end
    square = derivative_rule(square_graph; primal = :y, covector = :y_bar,
        cotangents = (s = :s_bar,), name = :square)
    @test only(only(Enzyme.autodiff(Reverse, Const(square), Active, Active(x)))) ===
        Float32(2 * x * 1.0)
    @test only(only(Enzyme.autodiff(Reverse, Const(square), Active, Active(1.5)))) ===
        2 * 1.5 * 1.0
    # Batch reverse (width 2): a Float32 cell read from and stored to memory
    # takes each lane's cotangent in its own type, through a scalar rule and
    # through a vector rule's Float64 result.
    store!(out, z) = (out[1] = narrow(z[1], b); nothing)
    z, dz = [x], (Float32[0], Float32[0])
    Enzyme.autodiff(Reverse, Const(store!), Const,
        BatchDuplicated(Float32[0], (Float32[1], Float32[2])), BatchDuplicated(z, dz))
    @test (dz[1][1], dz[2][1]) === (Float32(dy_dx), Float32(2dy_dx))
    store_square!(out, z) = (out[1] = square(z[1]); nothing)
    z, dz = [x], (Float32[0], Float32[0])
    Enzyme.autodiff(Reverse, Const(store_square!), Const,
        BatchDuplicated(Float32[0], (Float32[1], Float32[2])), BatchDuplicated(z, dz))
    @test (dz[1][1], dz[2][1]) === (Float32(2 * x * 1.0), Float32(2 * x * 2.0))

    # Forward: the tangent of a Float32 primal is Float32, alone, with the
    # primal, and per lane of a batch.
    @test only(Enzyme.autodiff(Forward, Const(narrow), Duplicated,
        Duplicated(x, 1f0), Const(b))) === Float32(dy_dx)
    @test Tuple(Enzyme.autodiff(ForwardWithPrimal, Const(narrow), Duplicated,
        Duplicated(x, 1f0), Duplicated(b, 2f0))) ===
        (Float32(dy_dx + 2dy_db), y)
    batched = only(Enzyme.autodiff(Forward, Const(narrow), BatchDuplicated,
        BatchDuplicated(x, (1f0, 0f0)), BatchDuplicated(b, (0f0, 1f0))))
    @test Tuple(batched) === (Float32(dy_dx), Float32(dy_db))
end

module DerivativeRuleRegionGraphs
using ReactiveKernels
using ReactiveKernels: plate, scan

@kernel decay(ts, q) = begin
    y = plate(ts, Ref(q)) do t, q
        q[1] * exp(-q[2] * t)
    end
    return y
end
@kernel recurrence(ts, q) = begin
    y = scan(ts, Ref(q); init = 0.0) do c, t, q
        n = c * exp(-q[2]) + q[1] * t
        (n, n)
    end
    return y
end
# The primal is a plate (the spliced child); the reverse branch reads it.
@kernel decay_rule(ts::Vector{Float64}, q::Vector{Float64}, y_bar::Vector{Float64}) = begin
    y::Vector{Float64} = decay(ts, q)
    ts_bar::Vector{Float64} = -q[2] .* y_bar .* y
    q_bar::Vector{Float64} = [sum(y_bar .* y) / q[1], -sum(y_bar .* ts .* y)]
    return y, ts_bar, q_bar
end
# A scan primal, and a reverse branch that is itself a plate over the primal.
@kernel recurrence_rule(ts::Vector{Float64}, q::Vector{Float64},
        y_bar::Vector{Float64}) = begin
    y::Vector{Float64} = recurrence(ts, q)
    weighted = plate(y_bar, y) do b, v
        b * v
    end
    ts_bar::Vector{Float64} = y_bar .* 0.0
    q_bar::Vector{Float64} = [sum(weighted) / q[1], 0.0]
    return y, ts_bar, q_bar
end
const decay_primitive = derivative_rule(decay_rule; primal = :y, covector = :y_bar,
    cotangents = (ts = :ts_bar, q = :q_bar), name = :decay)
# The rule as an operation of a prepared kernel.
@kernel decay_loss(q::Vector{Float64}, ts::Vector{Float64}, w::Vector{Float64}) = begin
    y = decay_primitive(ts, q)
    total::Float64 = sum(y .* w)
    return total
end
end # module

const _DRR = DerivativeRuleRegionGraphs

# Source plans are build-time metadata. The tables passed to compiled native
# regions must still be plain values (`_rule_execution_isbits`), and calls
# must not allocate for plans.
include("rule_execution_tables.jl")
function _rule_call_allocations(f, ts, q)
    f(ts, q)
    @allocated f(ts, q)
end

# A comprehension is a closure of Julia's. Only the plan has its text, so the primal cut
# that has one keeps it, as for a plate. A cut of other operations needs none.
@testset "a derivative rule whose value is a comprehension" begin
    @kernel listed_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64) = begin
        y::Vector{Float64} = [a * v^2 for v in x]
        dy::Vector{Float64} = da .* x .^ 2 .+ 2 .* a .* x .* dx
        return y, dy
    end
    listed = derivative_rule(listed_graph; primal = :y, directions = (x = :dx, a = :da),
        tangent = :dy, name = :listed)
    x, a = [1.0, -2.0, 0.5], 0.5
    @test @inferred(listed(x, a)) == a .* x .^ 2
    @test forward_cut(listed, x, a, one.(x), 2.0) == (a .* x .^ 2, 2 .* x .^ 2 .+ 2 .* a .* x)
    @test only(listed.primal_ops) isa ReactiveKernels._RuleRegion
    @test any(r -> r.op isa ReactiveKernels._KernelSourceOp, only(listed.primal_ops).plan.recipes)
    @test _rule_execution_isbits(listed)
    # Its call is that of the prepared kernel.
    compiled = prepare(listed_graph; have = (:x, :a), want = :y)
    @test _rule_call_allocations(listed, x, a) <= _rule_call_allocations(compiled, x, a)
end

# So does one with an expression that calls a kernel with a loop: a kernel that the module
# names is prepared by itself for such a call.
@kernel summed_child(x, a) = begin
    y = scan(x, Ref(a); init = 0.0) do carry, v, a
        next = carry + a * v
        (next, next)
    end
end
@kernel calls_child_graph(x::Vector{Float64}, a::Float64, dx::Vector{Float64}, da::Float64) = begin
    y::Vector{Float64} = 2 .* (a > 1.0 ? summed_child(x, a) : x .+ a)
    dy::Vector{Float64} = a > 1.0 ? 2 .* cumsum(da .* x .+ a .* dx) : 2 .* (dx .+ da)
    return y, dy
end
@testset "a derivative rule whose value calls a prepared kernel in an expression" begin
    calls_child = derivative_rule(calls_child_graph; primal = :y, directions = (x = :dx, a = :da),
        tangent = :dy, name = :calls_child)
    x = [1.0, -2.0, 0.5]
    @test @inferred(calls_child(x, 2.0)) == 4 .* cumsum(x)
    @test calls_child(x, 0.5) == 2 .* x .+ 1
    @test forward_cut(calls_child, x, 2.0, one.(x), 0.0) == (4 .* cumsum(x), 4 .* cumsum(one.(x)))
    @test only(calls_child.primal_ops) isa ReactiveKernels._RuleRegion
    @test _rule_execution_isbits(calls_child)
    compiled = prepare(calls_child_graph; have = (:x, :a), want = :y)
    @test _rule_call_allocations(calls_child, x, 2.0) <= _rule_call_allocations(compiled, x, 2.0)
end

@testset "vector derivative rule: plates and scans in the graph" begin
    decay = _DRR.decay_primitive
    recurrence = derivative_rule(_DRR.recurrence_rule; primal = :y, covector = :y_bar,
        cotangents = (ts = :ts_bar, q = :q_bar), name = :recurrence)
    ts = collect(range(0.0, 5.0; length = 7)); q = [1.2, 0.3]
    ȳ = [0.5, -0.2, 0.1, 0.9, -0.4, 0.3, 0.7]
    # Each cut is the prepared graph's lowering, so its values are that kernel's.
    @test decay(ts, q) == prepare(_DRR.decay_rule; have = (:ts, :q), want = :y)(ts, q)
    @test recurrence(ts, q) == prepare(_DRR.recurrence_rule; have = (:ts, :q), want = :y)(ts, q)
    reverse_graph = prepare(_DRR.decay_rule; have = (:ts, :q, :y_bar), want = (:ts_bar, :q_bar))
    @test reverse_cut(decay, Val(3), ts, q, ȳ) == reverse_graph(ts, q, ȳ)
    # The staging retains the primal plate's output rather than recomputing it.
    @test stage_residuals(decay, Val(3)) == (:ts, :q, :y)
    @test stage_residuals(decay, Val(2)) == (:ts, :q, :y)
    @test stage_residuals(recurrence, Val(2)) == (:q, :y)
    # The plate region's stage cut names the authored `y` apart from the
    # spliced child's own `y` (`y_4`); the residual is still found in that cut
    # and identified as the primal output.
    @test ReactiveKernels._stage_residual_sources(decay, Val(3)) == (1, 2, 0)
    for rule in (decay, recurrence), mask in 1:3
        _, residuals = stage_primal(rule, Val(mask), ts, q)
        @test stage_reverse(rule, Val(mask), residuals, ȳ) ==
            reverse_cut(rule, Val(mask), ts, q, ȳ)
    end
    # A region retains its authored plan for source emission. Only the native
    # execution tables need to be isbits; source metadata is never an operand.
    for (rule, graph) in ((decay, _DRR.decay_rule), (recurrence, _DRR.recurrence_rule))
        @test _rule_execution_isbits(rule)
        compiled = prepare(graph; have=(:ts, :q), want=:y)
        for n in (0, 7, 129)
            times = collect(range(0.0, 5.0; length=n))
            @test @inferred(rule(times, q)) == compiled(times, q)
            @test _rule_call_allocations(rule, times, q) <=
                _rule_call_allocations(compiled, times, q)
        end
    end
    # Enzyme stages through the generated adapter.
    w = [1.0, -0.5, 0.25, 2.0, 0.0, -1.0, 0.5]
    y = decay(ts, q)
    @test only(Enzyme.gradient(Reverse, Const(qq -> sum(decay(ts, qq) .* w)), q)) ≈
        [sum(w .* y) / q[1], -sum(w .* ts .* y)]
    @test only(Enzyme.gradient(Reverse, Const(tt -> sum(decay(tt, q) .* w)), ts)) ≈
        -q[2] .* w .* y
    # Inside a prepared kernel, through DifferentiationInterface's plain backend.
    ad = prepare_ad(prepare(_DRR.decay_loss), AutoEnzyme(; mode = Enzyme.Reverse),
                    q, ts, w; active = :q)
    value, g = ad_value_and_gradient(ad, q, ts, w)
    @test value ≈ sum(y .* w)
    @test g ≈ [sum(w .* y) / q[1], -sum(w .* ts .* y)]
end
