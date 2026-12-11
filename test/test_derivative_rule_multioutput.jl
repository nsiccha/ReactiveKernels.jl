using ReactiveKernels
using ReactiveKernels: derivative_cut, forward_cut, reverse_cut,
    stage_primal, stage_reverse, stage_residuals
using DifferentiationInterface: AutoEnzyme, gradient
import Enzyme
using Test

module MultiOutputDerivativeRuleGraphs
using ReactiveKernels
value(a, b) = exp(a * b)
function joint(a, b)
    y = exp(a * b)
    return y, b * y, a * y
end
pullback(da, db, seed) = (seed * da, seed * db)

function make_graph(value_op = value, joint_op = joint, pullback_op = pullback)
    @kernel graph(a::Float64, b::Float64, adot::Float64, bdot::Float64,
            seed::Float64) = begin
        y::Float64 = value_op(a, b)
        @recipe (y, da::Float64, db::Float64) = joint_op(a, b)
        ydot::Float64 = da * adot + db * bdot
        (abar::Float64, bbar::Float64) = pullback_op(da, db, seed)
        return y, ydot, abar, bbar
    end
    return graph
end
make_rule(graph) = derivative_rule(graph; primal = :y,
    directions = (a = :adot, b = :bdot), tangent = :ydot,
    covector = :seed, cotangents = (a = :abar, b = :bbar))
function make_scalar_graph(value_op, joint_op)
    @kernel graph(a::Float64, b::Float64) = begin
        y::Float64 = value_op(a, b)
        @recipe (y, da::Float64, db::Float64) = joint_op(a, b)
        return y, da, db
    end
    return graph
end
const rule = make_rule(make_graph())
objective(x) = rule(x[1], x[2])
end

@testset "joint mathematical recipes in generated derivative rules" begin
    G = MultiOutputDerivativeRuleGraphs
    calls = zeros(Int, 3)
    value_op(a, b) = (calls[1] += 1; G.value(a, b))
    joint_op(a, b) = (calls[2] += 1; G.joint(a, b))
    pullback_op(a, b, seed) = (calls[3] += 1; G.pullback(a, b, seed))
    spec = G.make_graph(value_op, joint_op, pullback_op)
    rule = G.make_rule(spec)
    @test calls == [0, 0, 0]  # construction/planning never runs the math

    a, b, seed = .3, .7, 2.
    y, da, db = G.joint(a, b)
    @test rule(a, b) == y
    @test calls == [1, 0, 0]  # no partial-producing recipe on the primal path

    for mask in (1, 2, 3)
        fill!(calls, 0)
        primal, tape = stage_primal(rule, Val(mask), a, b)
        @test primal == y
        @test calls == [0, 1, 0]  # joint recipe once; no separate value pass
        @test stage_residuals(rule, Val(mask)) == (:da, :db)
        selected = Tuple((seed * da, seed * db)[i] for i in 1:2
            if (mask >> (i - 1)) & 1 == 1)
        @test stage_reverse(rule, Val(mask), tape, seed) == selected
        @test calls == [0, 1, 1]  # reverse contracts the saved partials
        @test reverse_cut(rule, Val(mask), a, b, seed) == selected
        @test calls == [0, 2, 2]
    end

    fill!(calls, 0)
    @test forward_cut(rule, a, b, 1., 2.) == (y, da + 2db)
    @test calls == [0, 1, 0]

    # The same graph still uses ordinary bound preparation: frozen work runs
    # once, and a new binding recomputes from the changed mathematical inputs.
    fill!(calls, 0)
    frozen = prepare(spec; have = (:a, :b), want = :y, bound = (; a, b))
    @test calls == [1, 0, 0]
    for _ in 1:3
        @test Base.invokelatest(frozen) == y
    end
    @test calls == [1, 0, 0]
    rebound = prepare(spec; have = (:a, :b), want = :y, bound = (; a = a + 1, b))
    @test Base.invokelatest(rebound) == G.value(a + 1, b)
    @test calls == [2, 0, 0]

    # The scalar generator shares the same encoding/lowering boundary.
    scalar = scalar_derivative_rule(G.make_scalar_graph(value_op, joint_op);
        primal = :y, partials = (a = :da, b = :db))
    @test scalar(a, b) == y
    @test derivative_cut(scalar, (true, true), a, b) == (y, da, db)

    # Ordinary reverse AD reaches the generated adapter. The instrumented
    # call counters above are not part of this pure mathematical graph.
    @test gradient(G.objective, AutoEnzyme(; mode = Enzyme.Reverse), [a, b]) ≈ [da, db]
    @test @inferred(G.rule(a, b)) == y
    @test @inferred(stage_primal(G.rule, Val(3), a, b))[1] == y
end

module EncodedDeclarationGraphs
using ReactiveKernels

@kernel identity_graph(x::Real, xdot::Real, seed::Real) = begin
    y::Float64 = x
    ydot::Float64 = xdot
    xbar::Float64 = seed
    return y, ydot, xbar
end
const identity_rule = derivative_rule(identity_graph; primal = :y,
    directions = (x = :xdot,), tangent = :ydot,
    covector = :seed, cotangents = (x = :xbar,))

@kernel scalar_graph(x::Real) = begin
    y::Float64 = x
    dx::Float64 = 1
    return y, dx
end
const scalar_rule = scalar_derivative_rule(scalar_graph;
    primal = :y, partials = (x = :dx,))

@kernel unused_graph(x::Float64) = begin
    y::Float64 = 1
    dx::Float64 = 0
    return y, dx
end
const unused_rule = scalar_derivative_rule(unused_graph;
    primal = :y, partials = (x = :dx,))

@kernel strict_child(x::Float64) = x
@kernel nested_graph(x::Real) = begin
    y = strict_child(x)
    dx::Float64 = 1
    return y, dx
end
const nested_rule = scalar_derivative_rule(nested_graph;
    primal = :y, partials = (x = :dx,))
end

@testset "encoded derivative cuts preserve authored checks and conversions" begin
    G = EncodedDeclarationGraphs
    @test @inferred(G.scalar_rule(2)) === 2.0
    @test derivative_cut(G.scalar_rule, (true,), 2) === (2.0, 1.0)
    @test_throws MethodError G.scalar_rule("2")
    @test G.unused_rule(2.0) === 1.0
    @test_throws MethodError G.unused_rule(2)
    @test_throws MethodError derivative_cut(G.unused_rule, (true,), 2)
    @test G.nested_rule(2.0) === 2.0
    @test derivative_cut(G.nested_rule, (true,), 2.0) === (2.0, 1.0)
    @test_throws MethodError G.nested_rule(2)
    @test_throws MethodError derivative_cut(G.nested_rule, (true,), 2)
    @test @inferred(G.identity_rule(2)) === 2.0
    @test forward_cut(G.identity_rule, 2, 3) === (2.0, 3.0)
    @test reverse_cut(G.identity_rule, Val(1), 2, 5) === (5.0,)
    @test_throws MethodError forward_cut(G.identity_rule, "2", 3)
    @test_throws MethodError reverse_cut(G.identity_rule, Val(1), "2", 5)
    @test_throws MethodError stage_primal(G.identity_rule, Val(1), "2")
    primal, tape = stage_primal(G.identity_rule, Val(1), 2)
    @test primal === 2.0
    @test stage_reverse(G.identity_rule, Val(1), tape, 5) === (5.0,)
    @test_throws MethodError stage_reverse(G.identity_rule, Val(1), tape, "5")
end
