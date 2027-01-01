# Stable algebraic rewrites (`src/stable_rewrites.jl`): a prepared program
# computes numerically fragile compositions in their stable form by default,
# and `simplify = false` keeps the literal arithmetic (snag
# `rk-stable-algebr-e6eb8f42`, user decision
# `ReactiveKernels:snag.rk-stable-algebr-e6eb8f42/decisions/2026-11-08T04-13-58-283-17d8927`,
# option 1). The literal `log(exp(u))` is `-Inf` below u = -745, so the literal
# program's value is `Inf` there. Its ordinary reverse forms `0 * Inf`, and
# which edge is then `NaN` depends on Enzyme (Julia 1.10.12): registered
# 0.13.224 returns the exact derivative at both, its dogfood line `875a279fa`
# at u = 800 and `NaN` at u = -800 (todo 0f0a3be). The literal controls
# therefore read the value. The oracle for every value and derivative below is
# the stable mathematics in BigFloat.
module StableRewritesTest

import Enzyme
import SpecialFunctions
using ReactiveKernels
using ReactiveKernels: LogExpFunctions
using ReactiveKernelsDistributionKernels: DistributionKernelSources
using Test

const RK = ReactiveKernels
const log1pexp = LogExpFunctions.log1pexp
const logistic = LogExpFunctions.logistic
const logit = LogExpFunctions.logit
const normal = DistributionKernelSources.normal
const bernoulli = DistributionKernelSources.bernoulli

_reverse(k, args...) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                                       map(Enzyme.Active, args)...)[1]
# The ordinary reverse gradient of `k` in its vector argument.
function _vgradient(k, x::Vector{Float64})
    dx = zero(x)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                    Enzyme.Duplicated(copy(x), dx))
    dx
end
# The ordinary reverse derivative of `k` in its scalar first argument, the
# other arguments held constant.
_scalar_reverse(k, u::Float64, rest...) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k),
    Enzyme.Active, Enzyme.Active(u), map(Enzyme.Const, rest)...)[1][1]
_code(k) = string(code_expr(k))
# Count calls to exp, including its native wrapper. A function passed to a
# stable helper as an argument does not itself evaluate the exponential.
_exp_calls(x) = 0
function _exp_calls(ex::Expr)
    ex.head in (:quote, :inert) && return 0
    calls_exp = Meta.isexpr(ex, :call, 2) &&
                RK._rw_is_exp(RK._rw_resolve(ex.args[1], @__MODULE__))
    calls_exp + sum(_exp_calls, ex.args; init = 0)
end
# Relative agreement with a BigFloat oracle, absolute near zero.
_close(x, oracle; rtol = 1e-13, atol = 1e-300) =
    isfinite(x) && abs(x - Float64(oracle)) <= max(atol, rtol * abs(Float64(oracle)))

@kernel stable_roundtrip(u::Float64) = begin
    s = exp(u)
    r = log(s)
    out = log1pexp(-r)
    return out
end

@kernel stable_guarded_denominator(u::Float64, y::Float64, take::Bool) = begin
    scale = 1.0 * exp(u)
    out = y / (take ? scale : sqrt(-y))
    return out
end

@testset "a lazy denominator keeps its choice and ordinary reverse" begin
    k = prepare(stable_guarded_denominator)
    literal = prepare(stable_guarded_denominator; simplify = false)
    # The untaken square root would throw. The selected reciprocal instead
    # stays finite beyond exp's range, including its ordinary derivative.
    @test k(800.0, 2.0, true) == 0.0
    @test _scalar_reverse(k, 800.0, 2.0, true) == 0.0
    @test k(800.0, -4.0, false) == -2.0
    @test _scalar_reverse(k, 800.0, -4.0, false) == 0.0
    @test_throws DomainError k(0.0, 2.0, false)
    for u in (-20.0, 0.4, 20.0), take in (false, true)
        @test k(u, -4.0, take) ≈ literal(u, -4.0, take) rtol = 1e-14
        @test _scalar_reverse(k, u, -4.0, take) ≈
            _scalar_reverse(literal, u, -4.0, take) rtol = 1e-14
    end
    # The numerator precedes the condition, and neither is duplicated.
    events = Int[]
    ast = :((u, events) -> begin
        (push!(events, 1); 2.0) / if (push!(events, 2); true)
            exp(u)
        else
            error("inactive denominator")
        end
    end)
    rewritten = RK._stable_rewrites(ast, ())
    # The closure is defined in a world newer than this testset's.
    @test Base.invokelatest(eval(rewritten), 800.0, events) == 0.0
    @test events == [1, 2]
end

@testset "log(exp(u)) across statements: finite where the literal is not" begin
    k = prepare(stable_roundtrip)
    literal = prepare(stable_roundtrip; simplify = false)
    @test occursin("_rk_log_of", _code(k))
    @test !occursin("Base.log(", _code(k))
    # The inner exponential nothing reads any more is gone, so its reverse
    # cannot form 0 * Inf either.
    @test _exp_calls(code_expr(k)) == 0
    @test occursin("Base.log(", _code(literal)) && !occursin("_rk_", _code(literal))
    for u in (-800.0, -746.0, -700.0, -1.5, 0.0, 2.5, 700.0, 709.0, 710.0, 800.0)
        U = big(u)
        @test _close(k(u), log1p(exp(-U)))
        @test _close(_reverse(k, u)[1], -1 / (1 + exp(U)))
    end
    # The literal program is the reported hole, kept under `simplify = false`.
    @test literal(-800.0) == Inf
    # Where the literal is finite the two agree to within its rounding.
    for u in (-30.0, -1.0, 0.0, 3.0, 40.0)
        @test k(u) ≈ literal(u) rtol = 1e-14
        @test _reverse(k, u)[1] ≈ _reverse(literal, u)[1] rtol = 1e-14
    end
end

@testset "prepare_ad and the nested setting" begin
    backend = RK.DifferentiationInterface.AutoEnzyme(mode = Enzyme.Reverse)
    p = prepare_ad(stable_roundtrip, backend, 0.0; active = :u, want = :out)
    for u in (800.0, -800.0)
        value, gradient = ad_value_and_gradient(p, u)
        @test isfinite(value) && isfinite(gradient)
    end
    literal = prepare_ad(stable_roundtrip, backend, 0.0; active = :u, want = :out,
                         simplify = false)
    @test first(ad_value_and_gradient(literal, -800.0)) == Inf
    # An enclosing setting reaches the preparations made inside it.
    inner = RK._with_simplify(false) do
        prepare(stable_roundtrip)
    end
    @test !occursin("_rk_", _code(inner))
    @test_throws ArgumentError prepare(stable_roundtrip; simplify = :yes)
    # A cache keeps one kernel per setting.
    cache = PreparationCache()
    a = prepare!(cache, stable_roundtrip)
    b = prepare!(cache, stable_roundtrip; simplify = false)
    @test occursin("_rk_", _code(a)) && !occursin("_rk_", _code(b))
    @test prepare!(cache, stable_roundtrip) === a
end

# Each rule, through a prepared kernel, against its BigFloat oracle where the
# literal composition overflows, underflows or loses its digits.
@kernel stable_log_logistic(x::Float64) = begin
    p = logistic(x)
    out = log(p)
    return out
end
@kernel stable_log1m_logistic(x::Float64) = begin
    p = logistic(x)
    out = log1p(-p)
    return out
end
@kernel stable_log_one_minus(x::Float64) = begin
    p = logistic(x)
    out = log(1 - p)
    return out
end
@kernel stable_logit(x::Float64) = begin
    p = logistic(x)
    out = logit(p)
    return out
end
@kernel stable_log_odds(x::Float64) = begin
    p = logistic(x)
    out = log(p) - log1p(-p)
    return out
end
@kernel stable_log_one_plus(x::Float64) = begin
    out = log(1 + x)
    return out
end
@kernel stable_expm1(x::Float64) = begin
    out = exp(x) - 1
    return out
end
@kernel stable_softplus(x::Float64) = begin
    out = log(1 + exp(x))
    return out
end
@kernel stable_softplus1p(x::Float64) = begin
    out = log1p(exp(x))
    return out
end
@kernel stable_logaddexp(a::Float64, b::Float64) = begin
    out = log(exp(a) + exp(b))
    return out
end
@kernel stable_logsumexp(x::Vector{Float64}) = begin
    out = log(sum(exp.(x)))
    return out
end
@kernel stable_inv(u::Float64) = begin
    s = exp(u)
    out = inv(s)
    return out
end
@kernel stable_inv_unit(u::Real) = begin
    s = exp(u) * 1.0
    out = inv(s)
    return out
end
@kernel scaled_inv(u::Float64, c::Float64) = begin
    out = inv(c * exp(u))
    return out
end
@kernel stable_div(u::Float64, x::Float64) = begin
    ell = exp(u)
    out = cos(x / ell)
    return out
end
@kernel stable_square(u::Float64) = begin
    s = exp(u)
    out = s^2
    return out
end
# A square the program discards: `exp(2u)` would overflow where `exp(u)` and
# its square's slope `2exp(u)` do not, and its zero adjoint would meet an
# infinite slope. (`s^2` with an `Int` literal is Base's compensated integer
# power, whose own reverse is not finite there.)
@kernel unselected_square(u::Float64, keep::Bool) = begin
    s = exp(u)
    out = ifelse(keep, s^2.0, 0.0)
    return out
end
@kernel stable_root_power(u::Float64) = begin
    s = exp(u)
    out = s^-0.5
    return out
end
@kernel stable_sqrt(u::Float64) = begin
    s = exp(u)
    out = sqrt(s)
    return out
end
@kernel stable_sigmoid(u::Float64) = begin
    p = 1 / (1 + exp(-u))
    out = log(p) + log1p(-p)
    return out
end
@kernel stable_exp_log(x::Float64) = begin
    s = abs2(x)
    out = exp(log(s))
    return out
end

@testset "the rule table" begin
    k = prepare(stable_log_logistic)
    for x in (-800.0, -40.0, 0.0, 40.0)
        X = big(x)
        @test _close(k(x), -log1p(exp(-X)))
        @test _close(_reverse(k, x)[1], 1 / (1 + exp(X)); atol = 1e-300)
    end
    k = prepare(stable_log1m_logistic)
    for x in (-40.0, 0.0, 40.0, 800.0)
        X = big(x)
        @test _close(k(x), -log1p(exp(X)))
        @test _close(_reverse(k, x)[1], -1 / (1 + exp(-X)))
    end
    k = prepare(stable_log_one_minus)
    @test _close(k(800.0), -800) && _close(k(40.0), -log1p(exp(big(40.0))))
    @test _close(prepare(stable_logit)(40.0), 40) && _close(prepare(stable_logit)(-800.0), -800)
    k = prepare(stable_log_odds)
    @test _close(k(40.0), 40) && _close(_reverse(k, 40.0)[1], 1)
    k = prepare(stable_log_one_plus)
    @test _close(k(1e-20), log1p(big(1e-20))) && _close(_reverse(k, 1e-20)[1], 1 / (1 + big(1e-20)))
    @test_throws DomainError k(-2.0)
    k = prepare(stable_expm1)
    @test _close(k(1e-20), expm1(big(1e-20)))
    for s in (prepare(stable_softplus), prepare(stable_softplus1p))
        @test _close(s(800.0), 800) && _close(_reverse(s, 800.0)[1], 1)
        @test _close(s(-40.0), log1p(exp(big(-40.0))))
    end
    k = prepare(stable_logaddexp)
    @test _close(k(800.0, 800.0), 800 + log(big(2)))
    @test all(g -> g == 0.5, _reverse(k, 800.0, 800.0))     # the literal's tie derivative
    @test all(g -> g == 0.5, _reverse(k, 1.0, 1.0))
    @test _close(k(800.0, -800.0), 800)
    k = prepare(stable_logsumexp)
    @test _close(k([800.0, 1.0]), 800 + log1p(exp(big(1.0) - 800)))
    @test _close(k([1.0, 2.0, 3.0]), log(sum(exp.(big.([1.0, 2.0, 3.0])))))
    @test k(Float64[]) == -Inf
    @test _vgradient(k, [2.0, 2.0]) == [0.5, 0.5]
    @test _vgradient(k, [800.0, 1.0]) ≈ [1.0, 0.0] atol = 1e-300
    k = prepare(stable_inv)
    @test _close(_reverse(k, -400.0)[1], -exp(big(400.0)))
    k = prepare(stable_inv_unit)
    @test _close(_reverse(k, -400.0)[1], -exp(big(400.0)))
    @test k(-90f0) isa Float64
    @test _close(k(-90f0), exp(big(90.0)))
    @test prepare(scaled_inv)(0.3, 2.0) ≈ exp(-0.3) / 2
    k = prepare(stable_div)
    @test isfinite(_reverse(k, -400.0, 1.0)[1])
    @test isinf(_reverse(prepare(stable_div; simplify = false), -400.0, 1.0)[1])
    k = prepare(stable_square)
    @test _close(k(-400.0), exp(big(-800.0))) && _close(_reverse(k, -400.0)[1], 2exp(big(-800.0)))
    # A power above 1 stays as written (`_rw_fused_power`): where it is
    # discarded its derivative is the authored 0, and a power below 1 is
    # still computed as one exponential, finite where `exp(u)` overflows.
    k = prepare(unselected_square)
    @test !occursin("_rk_pow_of", _code(k))
    @test k(500.0, false) == 0.0 && isinf(k(500.0, true))
    @test _scalar_reverse(k, 500.0, false) === 0.0
    @test _scalar_reverse(prepare(unselected_square; simplify = false), 500.0, false) === 0.0
    k = prepare(stable_root_power)
    @test occursin("_rk_pow_of", _code(k))
    @test _close(k(-800.0), exp(big(400.0))) && _close(_scalar_reverse(k, -800.0), -exp(big(400.0)) / 2)
    @test isinf(prepare(stable_root_power; simplify = false)(-800.0))
    k = prepare(stable_sqrt)
    @test _close(k(-800.0), exp(big(-400.0)))
    k = prepare(stable_sigmoid)
    for u in (-800.0, 0.0, 800.0)
        U = big(u)
        @test _close(k(u), -log1p(exp(-U)) - log1p(exp(U)))
    end
    k = prepare(stable_exp_log)
    @test k(3.0) === 9.0 && k(0.0) === 0.0
end

@kernel stable_broadcast(eta::Vector{Float64}) = begin
    rate = exp.(eta)
    out = sum(log.(rate))
    return out
end

@kernel stable_cell(eta::Vector{Float64}) = begin
    cells = plate(eta) do e
        s = exp(e)
        -log(s)
    end
    out = sum(cells)
    return out
end

@kernel stable_row_scale(eta::Vector{Float64}, y::Vector{Float64}) = begin
    lp = plate(eta, y) do e, yi
        normal(0.0, exp(e)).logpdf(yi)
    end
    total = sum(lp)
    return total
end

@kernel stable_shared_scale(u::Float64, y::Vector{Float64}) = begin
    sigma = exp(u)
    lp = plate(y) do yi
        normal(0.0, sigma).logpdf(yi)
    end
    total = sum(lp)
    return total
end

@testset "dotted calls and plate cells" begin
    k = prepare(stable_broadcast)
    @test _close(k([800.0, -800.0, 1.5]), 1.5)
    @test _vgradient(k, [800.0, -800.0, 1.5]) == [1.0, 1.0, 1.0]
    @test !occursin("Base.log", _code(k))
    # A cell's own composition of its argument.
    k = prepare(stable_cell)
    @test _close(k([800.0, -800.0, 1.0]), -1)
    @test _vgradient(k, [800.0, -800.0, 1.0]) == [-1.0, -1.0, -1.0]
    # A per-row scale computed in the cell, read by the law's log(scale).
    k = prepare(stable_row_scale)
    literal = prepare(stable_row_scale; simplify = false)
    @test occursin("_rk_log_of", _code(k))
    eta, y = [-0.3, 0.2, 1.1], [0.3, -0.2, 1.1]
    @test k(eta, y) ≈ literal(eta, y) rtol = 1e-14
    dk = zero(eta); dl = zero(eta)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                    Enzyme.Duplicated(copy(eta), dk), Enzyme.Const(y))
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(literal), Enzyme.Active,
                    Enzyme.Duplicated(copy(eta), dl), Enzyme.Const(y))
    @test dk ≈ dl rtol = 1e-13
    # A law's hoisted log(scale) reads the coordinate the scale was computed
    # from, across the plate boundary.
    k = prepare(stable_shared_scale)
    literal = prepare(stable_shared_scale; simplify = false)
    @test occursin("_rk_log_of", _code(k)) && !occursin("_rk_", _code(literal))
    y = [0.3, -0.2, 1.1]
    for u in (-2.0, 0.0, 0.7)
        @test k(u, y) ≈ literal(u, y) rtol = 1e-14
        @test _scalar_reverse(k, u, y) ≈ _scalar_reverse(literal, u, y) rtol = 1e-13
    end
end

# The probability form of a logistic regression (`reactivekernels-use` §4b)
# against the direct logit form, where the probability loses its digits.
@kernel stable_bernoulli_probability(eta::Vector{Float64}, y::Vector{Bool}) = begin
    lp = plate(eta, y) do e, yi
        bernoulli(logistic(e)).logpdf(yi)
    end
    total = sum(lp)
    return total
end
@kernel stable_bernoulli_logit(eta::Vector{Float64}, y::Vector{Bool}) = begin
    lp = plate(eta, y) do e, yi
        bernoulli(; logit = e).logpdf(yi)
    end
    total = sum(lp)
    return total
end

@testset "bernoulli(logistic(η)) reads η" begin
    k = prepare(stable_bernoulli_probability)
    direct = prepare(stable_bernoulli_logit)
    literal = prepare(stable_bernoulli_probability; simplify = false)
    for (eta, y) in (([20.0], [false]), ([40.0], [false]), ([-40.0], [true]),
                     ([0.3, -1.2, 2.0], [true, false, true]))
        @test k(eta, y) ≈ direct(eta, y) rtol = 1e-15
    end
    # The written probability form loses the tail: η = 20, y = false.
    @test !isapprox(literal([20.0], [false]), direct([20.0], [false]); rtol = 1e-12)
end

# The other preparations that compile their own programs: a compiled reactive
# state, `plate(spec; batched)` and position batching (`vectorize`). Each
# computes the stable form `prepare` computes and keeps the literal under
# `simplify = false` (todo `1vfxr65`).
@kernel stable_one_statement(u::Float64) = begin
    out::Float64 = log1pexp(-log(exp(u)))
end

const _EDGES = (-800.0, 710.0, 800.0)
_edge_value(u) = log1p(exp(-big(u)))
_edge_derivative(u) = -1 / (1 + exp(big(u)))

# The reactive getter of `want` at `u`.
function _reactive_value(program, want, u)
    state = program(u)
    get!(state, statevalue(program, want))
end
# The derivative in `u` of the one recipe the getter of `want` calls: the
# operation in its callables table, differentiated alone. Differentiating
# through constructing the state stores the program's constant graph into
# differentiable memory, which registered Enzyme on Julia 1.13 refuses
# (`EnzymeRuntimeActivityError`); that is not what this checks.
function _reactive_derivative(program, want, u)
    getter = program.getters[RK._slot_index(statevalue(program, want))]
    _scalar_reverse(only(getter.callables), u)
end

@testset "a compiled reactive state rewrites each recipe's own source" begin
    program = prepare_reactive(stable_one_statement)
    literal = prepare_reactive(stable_one_statement; simplify = false)
    out = stable_one_statement.out
    for u in _EDGES
        @test _close(_reactive_value(program, out, u), _edge_value(u))
        @test _close(_reactive_derivative(program, out, u), _edge_derivative(u))
        @test _reactive_value(program, out, u) == prepare(stable_one_statement)(u)
    end
    @test _reactive_value(literal, out, -800.0) == Inf
    # The getters call the recipe through the table either way; the table
    # holds the rewritten source.
    getter(p) = p.getters[RK._slot_index(statevalue(p, out))]
    @test getter(program).ast == getter(literal).ast
    @test only(getter(program).callables) isa RK._StableRecipeOp
    @test !(only(getter(literal).callables) isa RK._StableRecipeOp)
    # Every value of a reactive state is a slot `freeze!` can set, so a
    # composition across two values is computed as written: `r = log(s)` reads
    # `s`'s slot.
    roundtrip = prepare_reactive(stable_roundtrip)
    state = roundtrip(800.0)
    @test get!(state, statevalue(roundtrip, stable_roundtrip.r)) == Inf
    freeze!(state, statevalue(roundtrip, stable_roundtrip.s), 2.0)
    @test get!(state, statevalue(roundtrip, stable_roundtrip.r)) == log(2.0)
    @test all(op -> !(op isa RK._StableRecipeOp),
              first(roundtrip.getters).callables)
end

# `plate(spec; batched)` reduces into a value of the want's declared type.
@kernel stable_batched_chain(u::Float64, c::Float64) = begin
    s::Float64 = exp(u)
    r::Float64 = log(s)
    out::Float64 = log1pexp(-r) + c
end
@kernel stable_batched_scale(y::Float64, u::Float64) = begin
    sigma::Float64 = exp(u)
    log_sigma::Float64 = log(sigma)
    lp::Float64 = -log_sigma - (y / sigma)^2 / 2
end

# The statements of `k`'s program before its loops, and the statement with the
# loops: a direct one for an array and one for any other argument.
_holds_loop(x) = x isa Expr && (x.head === :for || any(_holds_loop, x.args))
function _around_loop(k)
    body = code_expr(k).args[2].args
    at = findfirst(_holds_loop, body)
    @test !any(_holds_loop, body[(at + 1):end])
    body[1:(at - 1)], body[at]
end

@testset "plate(spec; batched): the stable forms, hoisted values still hoisted" begin
    k = plate(stable_batched_chain; have = (:u, :c), want = :out, batched = :u)
    literal = plate(stable_batched_chain; have = (:u, :c), want = :out, batched = :u,
                    simplify = false)
    collected = plate(stable_batched_chain; have = (:u, :c), want = :out, batched = :u,
                      reduce = nothing)
    us = collect(_EDGES)
    @test all(_close.(collected(us, 0.0), _edge_value.(us)))
    @test _close(k(us, 0.0), sum(_edge_value, us))
    du = zero(us)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                    Enzyme.Duplicated(copy(us), du), Enzyme.Const(0.0))
    @test all(_close.(du, _edge_derivative.(us)))
    @test literal([-800.0], 0.0) == Inf
    @test occursin("_rk_log_of", _code(k)) && !occursin("_rk_", _code(literal))
    for u in (-30.0, -1.0, 0.0, 3.0, 40.0)
        @test k([u, u + 1], 0.5) ≈ literal([u, u + 1], 0.5) rtol = 1e-14
    end
    # A shared scale is computed once, above the loop. A composition inside
    # that region is rewritten; one the loop reads per element keeps reading
    # the hoisted value, so no exponential runs per element.
    k = plate(stable_batched_scale; have = (:y, :u), want = :lp, batched = :y)
    literal = plate(stable_batched_scale; have = (:y, :u), want = :lp, batched = :y,
                    simplify = false)
    before, loop = _around_loop(k)
    @test occursin("_rk_log_of", string(before))
    @test sum(_exp_calls, before) == 1
    @test _exp_calls(loop) == 0
    @test !occursin("_rk_", string(loop))
    ys = [0.3, -1.2, 2.0]
    @test _close(k(ys, 800.0), -3 * big(800.0))
    @test literal(ys, 800.0) == -Inf
    @test k(ys, 0.7) ≈ literal(ys, 0.7) rtol = 1e-14
end

@testset "vectorize: each part of the position driver" begin
    scalar = prepare(stable_roundtrip)
    v = vectorize(scalar; batched = :u)
    literal = vectorize(scalar; batched = :u, simplify = false)
    us = collect(_EDGES)
    @test v isa RK.GraphReplicatedKernel
    @test all(_close.(v(us), _edge_value.(us)))
    du = zero(us)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(x -> sum(v(x))), Enzyme.Active,
                    Enzyme.Duplicated(copy(us), du))
    @test all(_close.(du, _edge_derivative.(us)))
    @test v(us) == map(scalar, us)
    @test occursin("_rk_log_of", _code(v)) && !occursin("_rk_", _code(literal))
    @test literal([-800.0]) == [Inf]
    # The setting reaches `prepare_batched`'s scalar kernel and driver alike.
    @test prepare_batched(stable_roundtrip; batched = :u, simplify = false)([-800.0]) ==
          [Inf]
    # A shared scale: the prefix computes it once and its own `log` stably; the
    # per-position residual reads the hoisted value.
    s = vectorize(prepare(stable_batched_scale); batched = :y)
    ys = [0.3, -1.2, 2.0]
    @test all(_close.(s(ys, 800.0), -big(800.0)))
end

@kernel stable_guarded(x::Float64) = begin
    out = x > 0 ? log(exp(sqrt(x))) : 0.0
    return out
end
@kernel stable_unproven(x::Float64) = begin
    out = exp(log(x))
    return out
end
@kernel stable_matrix(A::Matrix{Float64}) = begin
    out = log(exp(A))
    return out
end
@kernel stable_float32(u::Float32) = begin
    s = exp(u)
    out = log(s)
    return out
end
nonconst_exp = exp

@testset "semantics the rewrites keep" begin
    # Lazy branches stay lazy: the arm is rewritten inside the arm.
    k = prepare(stable_guarded)
    @test k(-1.0) === 0.0 && k(4.0) == 2.0
    @test _close(k(1.0e6), 1000)
    # exp(log(x)) of an unproven x keeps log's DomainError.
    @test !occursin("_rk_", _code(prepare(stable_unproven)))
    @test_throws DomainError prepare(stable_unproven)(-1.0)
    # A non-Real operand runs the literal composition.
    A = [0.2 0.1; 0.1 0.3]
    @test prepare(stable_matrix)(A) == prepare(stable_matrix; simplify = false)(A)
    # Result types are the literal's.
    @test prepare(stable_float32)(1.5f0) isa Float32
    # A callee bound to a non-constant global may change: never matched.
    @test RK._rw_resolve(GlobalRef(@__MODULE__, :nonconst_exp), @__MODULE__) === nothing
    @test RK._rw_resolve(GlobalRef(Base, :exp), @__MODULE__) === exp
end

@testset "helpers: stable methods for Real, the literal otherwise" begin
    @test RK._rk_log_of(exp, 3) === 3.0
    @test RK._rk_log_of(exp, 2.5f0) === 2.5f0
    @test RK._rk_pow_of(exp, 1.0f0, Val(2)) isa Float32
    @test RK._rk_inv_of(exp, -90, 1f0, true) === exp(90.0)
    @test RK._rk_log_one_plus(1.0, 1.0f-3) isa Float64
    @test RK._rk_log_one_plus(1, 1.0f-3) isa Float32
    @test RK._rk_logsumexp([Inf, 1.0]) == Inf
    @test isnan(RK._rk_logsumexp([NaN, 1.0]))
    @test RK._rk_logsumexp([-Inf, -Inf]) == -Inf
    A = [0.2 0.1; 0.1 0.3]
    @test RK._rk_log_of(exp, A) == log(exp(A))
    @test RK._rk_inv_of(exp, A, 1.0, true) == inv(1.0 * exp(A))
    @test RK._rk_inv_of(exp, A, 1.0, false) == inv(exp(A) * 1.0)
    @test RK._rk_pow_of(exp, A, Val(2)) == exp(A)^2
end

# A law's argument behind RKPPL's Float64 port, `1.0 * s` (todo 0y7sma9):
# `log(1.0 * exp(u))` reads `u`, and `log(1.0 * logistic(u))` is its
# log-logistic, each converted as the product would be.
@kernel stable_unit_log_exp(u::Float64) = begin
    s = exp(u)
    scale = 1.0 * s
    out = log(scale)
    return out
end
@kernel stable_unit_log_logistic(u::Float64) = begin
    p = logistic(u)
    out = log(1.0 * p)
    return out
end

@testset "log of a unit product reads what the product converts" begin
    k = prepare(stable_unit_log_exp)
    @test occursin("_rk_log_unit_of", _code(k))
    @test occursin("Base.log(", _code(prepare(stable_unit_log_exp; simplify = false)))
    for u in (-800.0, -1.5, 0.0, 709.0, 800.0)
        @test k(u) == u
        @test _reverse(k, u)[1] == 1.0
    end
    k = prepare(stable_unit_log_logistic)
    @test occursin("_rk_log_unit_of", _code(k))
    for x in (-800.0, -40.0, 0.0, 40.0)
        X = big(x)
        @test _close(k(x), -log1p(exp(-X)))
        @test _close(_reverse(k, x)[1], 1 / (1 + exp(X)); atol = 1e-300)
    end
    @test RK._rk_log_unit_of(1.0, exp, 2.5f0) === 2.5
    @test RK._rk_log_unit_of(1, exp, 2.5f0) === 2.5f0
    A = [0.2 0.1; 0.1 0.3]
    @test RK._rk_log_unit_of(1.0, exp, A) == log(1.0 * exp(A))
end

# The complement of a logistic and of an exponential (snag
# `rk-stable-rewrit-f6a60366`). A mean-precision Beta's second shape
# `(1 - logistic(eta)) * kappa` cancels to zero from eta ≈ 37, so its log
# density is -Inf where the exact one is finite; read from `eta`, it is
# accurate to eta ≈ 740, where `logistic(-eta)` itself leaves the normal range.
const beta_law = DistributionKernelSources.beta

@kernel stable_one_minus_logistic(x::Float64) = begin
    p = logistic(x)
    out = 1 - p
    return out
end
@kernel stable_one_minus_exp(x::Float64) = begin
    out = 1 - exp(x)
    return out
end
# `log` of a complement the pass rewrote one statement earlier.
@kernel stable_log_complement(x::Float64) = begin
    p = logistic(x)
    q = 1 - p
    out = log(q)
    return out
end
@kernel stable_log_complement_dotted(x::Vector{Float64}) = begin
    p = logistic.(x)
    q = 1 .- p
    out = sum(log.(q))
    return out
end
# The emitted form of a mean-precision Beta likelihood.
@kernel stable_beta_complement(eta::Vector{Float64}, y::Vector{Float64}, kappa::Float64) = begin
    mu = logistic.(eta)
    a = mu .* kappa
    b = (1 .- mu) .* kappa
    lp = plate(y, a, b) do yi, ai, bi
        beta_law(ai, bi).logpdf(yi)
    end
    total = sum(lp)
    return total
end

_complement(x) = 1 / (1 + exp(big(x)))
_complement_slope(x) = (e = exp(big(x)); -e / (1 + e)^2)
_beta_complement_oracle(eta, y, kappa) = sum(eachindex(y)) do i
    k = big(kappa)
    a = k / (1 + exp(-big(eta[i]))); b = k / (1 + exp(big(eta[i])))
    (a - 1) * log(big(y[i])) + (b - 1) * log1p(-big(y[i])) -
        (SpecialFunctions.loggamma(a) + SpecialFunctions.loggamma(b) - SpecialFunctions.loggamma(k))
end
# Its partial in eta[i], by a BigFloat central difference.
function _beta_complement_slope(eta, y, kappa, i; h = big(1e-30))
    up = big.(eta); up[i] += h
    down = big.(eta); down[i] -= h
    (_beta_complement_oracle(up, y, kappa) - _beta_complement_oracle(down, y, kappa)) / 2h
end
function _complement_gradient(k, eta, rest...)
    d = zero(eta)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                    Enzyme.Duplicated(copy(eta), d), map(Enzyme.Const, rest)...)
    d
end
# Calls of `f` in a prepared program, its callee resolved.
_calls_to(f, x) = 0
function _calls_to(f, ex::Expr)
    ex.head in (:quote, :inert) && return 0
    here = ex.head === :call && !isempty(ex.args) && RK._rw_resolve(ex.args[1], @__MODULE__) === f
    here + sum(a -> _calls_to(f, a), ex.args; init = 0)
end

@testset "1 - logistic(x) and 1 - exp(x) read x" begin
    k = prepare(stable_one_minus_logistic)
    literal = prepare(stable_one_minus_logistic; simplify = false)
    @test _calls_to(RK._rk_one_minus_of, code_expr(k)) == 1
    # The probability nothing reads any more is gone.
    @test _calls_to(logistic, code_expr(k)) == 0
    @test _calls_to(logistic, code_expr(literal)) == 1
    for x in (-800.0, -40.0, -1.0, 0.0, 2.0, 37.0, 40.0, 100.0, 700.0, 740.0, 800.0)
        @test _close(k(x), _complement(x))
        @test _close(_reverse(k, x)[1], _complement_slope(x))
    end
    # The reported hole, kept under `simplify = false`: the literal cancels to
    # zero from x = 37.
    @test literal(40.0) == 0
    # Where the literal keeps its digits the two agree to within its rounding.
    for x in (-30.0, -1.0, 0.0, 1.0, 3.0)
        @test k(x) ≈ literal(x) rtol = 1e-14
        @test _reverse(k, x)[1] ≈ _reverse(literal, x)[1] rtol = 1e-14
    end
    k = prepare(stable_one_minus_exp)
    @test occursin("_rk_one_minus_of", _code(k))
    @test _close(k(1e-20), -expm1(big(1e-20)))
    @test _close(_reverse(k, 1e-20)[1], -exp(big(1e-20)))
    @test k(800.0) == -Inf && k(-800.0) == 1
    # A log of the rewritten complement keeps the log1mlogistic form.
    for kernel in (stable_log_complement, stable_log_one_minus)
        k = prepare(kernel)
        @test occursin("_rk_log_one_minus_of", _code(k))
        @test _close(k(800.0), -800) && _close(_reverse(k, 800.0)[1], -1)
        @test _close(k(40.0), -log1p(exp(big(40.0))))
    end
    k = prepare(stable_log_complement_dotted)
    @test occursin("_rk_log_one_minus_of", _code(k))
    x = [800.0, 40.0, -800.0]
    @test _close(k(x), -800 - log1p(exp(big(40.0))))
    @test _vgradient(k, x) ≈ [-1.0, -Float64(1 / (1 + exp(-big(40.0)))), 0.0] atol = 1e-300
    # The Beta's second shape: finite and accurate to eta = 700, as the exact
    # density is; the literal is -Inf from eta = 40.
    k = prepare(stable_beta_complement)
    literal = prepare(stable_beta_complement; simplify = false)
    y, kappa = [0.2, 0.7, 0.4], 5.0
    for e in (-700.0, -40.0, 0.0, 2.0, 37.0, 40.0, 100.0, 700.0)
        eta = [e, e + 0.5, e - 0.25]
        @test _close(k(eta, y, kappa), _beta_complement_oracle(eta, y, kappa); rtol = 1e-12)
        g = _complement_gradient(k, eta, y, kappa)
        for i in eachindex(eta)
            @test _close(g[i], _beta_complement_slope(eta, y, kappa, i); rtol = 1e-10)
        end
    end
    @test literal(fill(40.0, 3), y, kappa) == -Inf
    eta = [0.3, -1.2, 2.0]
    @test k(eta, y, kappa) ≈ literal(eta, y, kappa) rtol = 1e-13
    @test _complement_gradient(k, eta, y, kappa) ≈ _complement_gradient(literal, eta, y, kappa) rtol = 1e-12
end

# A scalar definition whose operand is computed inline: the pass names the
# operand, whatever computes it, so the site reads through the definition as it
# does when the author named it (weekly review of 5 December, finding NA2: a
# Bernoulli cell over `p = logistic(a + b * x)` was NaN from a predictor of 37).
@kernel stable_inline_predictor(a::Float64, b::Float64, x::Float64, y::Float64) = begin
    p = logistic(a + b * x)
    out = y * log(p) + (1 - y) * log(1 - p)
    return out
end
@kernel stable_inline_standardized(x::Float64, m::Float64, s::Float64) = begin
    p = logistic((x - m) / s)
    out = log(p)
    return out
end
@kernel stable_inline_muladd(a::Float64, x::Float64, b::Float64) = begin
    s = 1 + exp(muladd(a, x, b))
    out = log(s)
    return out
end
@kernel stable_inline_cell(y::Vector{Float64}, x::Vector{Float64}, a::Float64, b::Float64) = begin
    lp = plate(y, x) do yi, xi
        p = logistic(a + b * xi)
        yi * log(p) + (1 - yi) * log(1 - p)
    end
    total::Float64 = sum(lp)
    return total
end
# An operand nothing reads through: the statement stays as authored.
@kernel stable_inline_unread(a::Float64, b::Float64, x::Float64) = begin
    p = logistic(a + b * x)
    out = p * x
    return out
end
const OPERAND_CALLS = Ref(0)
counted_operand(x) = (OPERAND_CALLS[] += 1; 2x)
first_operand(x) = x < 0 ? throw(DomainError(x, "first")) : x
second_operand(x) = x < 0 ? throw(DomainError(x, "second")) : x
@kernel stable_inline_counted(x::Float64) = begin
    p = logistic(counted_operand(x))
    out = log(p) + log(1 - p)
    return out
end
@kernel stable_inline_order(x::Float64) = begin
    p = logistic(first_operand(x) + second_operand(x))
    out = log(p)
    return out
end

_log_sigmoid(u) = -log1p(exp(-big(u)))

@testset "a definition's inline operand is read as a named one" begin
    k = prepare(stable_inline_predictor)
    for (a, y) in Iterators.product((-800.0, -40.0, 0.3, 37.0, 40.0, 700.0), (0.0, 1.0))
        eta = big(a) + big(0.5)
        @test _close(k(a, 0.5, 1.0, y), y == 1 ? _log_sigmoid(eta) : _log_sigmoid(-eta))
        # d/da of the Bernoulli log density: y - logistic(eta).
        slope = y == 1 ? 1 / (1 + exp(eta)) : -1 / (1 + exp(-eta))
        @test _close(_reverse(k, a, 0.5, 1.0, y)[1], slope; atol = 1e-15)
    end
    # The reported hole, kept under `simplify = false`: `log(1 - p)` is -Inf at
    # p = 1, times zero for the other outcome.
    literal = prepare(stable_inline_predictor; simplify = false)
    @test literal(40.0, 0.5, 1.0, 0.0) == -Inf
    @test isnan(literal(40.0, 0.5, 1.0, 1.0))

    @test _close(prepare(stable_inline_standardized)(-90.0, 10.0, 0.125), _log_sigmoid(-800))
    @test _close(prepare(stable_inline_muladd)(2.0, 400.0, 1.0), log1p(exp(big(801.0))))

    cell = prepare(stable_inline_cell)
    y, x = [0.0, 1.0, 1.0, 0.0, 1.0], [0.1, -0.3, 1.2, 0.7, 0.0]
    for a in (-700.0, 0.3, 40.0, 700.0)
        exact = sum(yi == 1 ? _log_sigmoid(big(a) + big(0.5) * xi) : _log_sigmoid(-(big(a) + big(0.5) * xi))
                    for (yi, xi) in zip(y, x))
        @test _close(cell(y, x, a, 0.5), exact)
    end

    # The operand is computed once, where the definition computed it, and its
    # parts in their authored order.
    OPERAND_CALLS[] = 0
    @test _close(prepare(stable_inline_counted)(20.0), _log_sigmoid(40) + _log_sigmoid(-40))
    @test OPERAND_CALLS[] == 1
    @test_throws DomainError(-1.0, "first") prepare(stable_inline_order)(-1.0)

    # A definition no rewrite reads through keeps its authored statement.
    unread = prepare(stable_inline_unread)
    @test _code(unread) == _code(prepare(stable_inline_unread; simplify = false))
end

# The written logistic `1 / (1 + exp(w))` is the logistic of `-w` for any `w`:
# `exp(-u)` written inline, its negation on a line of its own, an exponent that
# is no negation, and a definition whose exponent is computed inline.
@kernel stable_sigmoid_named(u::Float64) = begin
    v = -u
    p = 1 / (1 + exp(v))
    out = log(p) + log1p(-p)
    return out
end
@kernel stable_sigmoid_exponent(u::Float64) = begin
    p = 1 / (1 + exp(2.0 * u))
    out = log(p) + log1p(-p)
    return out
end
@kernel stable_sigmoid_inline_exponent(a::Float64, b::Float64, x::Float64) = begin
    p = 1 / (1 + exp(-(a + b * x)))
    q = log(p)
    r = log1p(-p)
    out = q + 2.0 * r
    return out
end

@testset "the written logistic reads any exponent" begin
    named = prepare(stable_sigmoid_named)
    exponent = prepare(stable_sigmoid_exponent)
    inline = prepare(stable_sigmoid_inline_exponent)
    for u in (-800.0, -40.0, 0.0, 3.0, 40.0, 800.0)
        @test _close(named(u), _log_sigmoid(u) + _log_sigmoid(-u))
        @test _close(_reverse(named, u)[1], 1 - 2 / (1 + exp(-big(u))))
        @test _close(exponent(u), _log_sigmoid(-2u) + _log_sigmoid(2u))
        eta = big(u) + big(0.5)
        @test _close(inline(u, 0.5, 1.0), _log_sigmoid(eta) + 2 * _log_sigmoid(-eta))
    end
    # Under `simplify = false` the literal composition is -Inf at the edges.
    @test prepare(stable_sigmoid_named; simplify = false)(800.0) == -Inf
    @test prepare(stable_sigmoid_exponent; simplify = false)(-800.0) == -Inf
end

# The probability's operand as a likelihood's location gives it: a plate
# output, which the program assigns twice (its buffer, then its narrowed
# array), and an inline linear predictor.
@kernel stable_complement_plate_output(u::Float64, x::Vector{Float64}, y::Vector{Float64},
                                       kappa::Float64) = begin
    eta = plate(x) do xi
        u + xi
    end
    mu = logistic.(eta)
    a = mu .* kappa
    b = (1 .- mu) .* kappa
    lp = plate(y, a, b) do yi, ai, bi
        beta_law(ai, bi).logpdf(yi)
    end
    total = sum(lp)
    return total
end
@kernel stable_complement_inline(u::Float64, x::Vector{Float64}, y::Vector{Float64},
                                 kappa::Float64) = begin
    mu = logistic.(u .+ 2.0 .* x)
    a = mu .* kappa
    b = (1 .- mu) .* kappa
    lp = plate(y, a, b) do yi, ai, bi
        beta_law(ai, bi).logpdf(yi)
    end
    total = sum(lp)
    return total
end
# A name the program assigns twice, with the definition reading it before or
# after its second assignment (`order`).
function _reassigned_complement(order::Symbol)
    plus, times, minus = GlobalRef(Base, :+), GlobalRef(Base, :*), GlobalRef(Base, :-)
    lg = GlobalRef(LogExpFunctions, :logistic)
    define = :(p = $lg(v))
    reassign = :(v = $times(v, 2.0))
    first, second = order === :before ? (define, reassign) : (reassign, define)
    Expr(:->, Expr(:tuple, :u), Expr(:block,
        :(v = $plus(u, 1.0)), first, second, :(q = $minus(1, p)), :(return q)))
end

# `prepare_nonallocating` needs the optional MutatingFunctions extension,
# which RK's runner never loads: test_nonallocating_core.jl, in the same
# process, requires it absent. run_nonallocating_integration.jl runs this file
# again with the extension loaded (test_stable_rewrites_nonallocating.jl,
# which checks that it is), so the non-allocating program is tested there.
const _STABLE_REWRITE_PREPARERS =
    Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) === nothing ?
    (prepare,) : (prepare, prepare_nonallocating)

@testset "a complement reads its location: plate outputs and inline predictors" begin
    # Read through a definition only while its operand still holds the value
    # the definition read.
    after = RK._stable_rewrites(_reassigned_complement(:after), ())
    before = RK._stable_rewrites(_reassigned_complement(:before), ())
    @test _calls_to(RK._rk_one_minus_of, after) == 1
    @test _calls_to(RK._rk_one_minus_of, before) == 0
    @test Base.invokelatest(eval(after), 39.0) ≈ Float64(_complement(80.0)) rtol = 1e-13
    @test Base.invokelatest(eval(before), 3.0) == 1 - logistic(4.0)
    y, kappa = [0.2, 0.7, 0.4], 5.0
    for (kernel, eta_of) in ((stable_complement_plate_output, (u, x) -> u .+ x),
                             (stable_complement_inline, (u, x) -> u .+ 2.0 .* x))
        x = [0.0, 0.5, -0.25]
        for prepared in map(p -> p(kernel), _STABLE_REWRITE_PREPARERS)
            @test occursin("_rk_one_minus_of", _code(prepared))
            for u in (-700.0, 0.0, 40.0, 700.0)
                eta = eta_of(u, x)
                @test _close(prepared(u, x, y, kappa), _beta_complement_oracle(eta, y, kappa);
                             rtol = 1e-12)
                g = _scalar_reverse(prepared, u, x, y, kappa)
                @test _close(g, sum(i -> _beta_complement_slope(eta, y, kappa, i), eachindex(eta));
                             rtol = 1e-10)
            end
        end
        @test !isfinite(prepare(kernel; simplify = false)(40.0, x, y, kappa))
    end
end

# The output of a plate has two assignments in the generated program. A
# second reader must see the same finished vector as the logistic does.
@kernel stable_log_plate(x::Vector{Float64}) = begin
    mu = plate(x) do xi
        2xi + 0.1
    end
    p = logistic.(mu)
    y = sum(log.(p))
end
_log_predictor(x::Float64) = 2x + 0.1
@kernel stable_log_readers(x::Vector{Float64}) = begin
    mu = plate(x) do xi
        _log_predictor(xi)
    end
    p = logistic.(mu)
    y = sum(log.(p)) + sum(mu)
end
_log_shift(x) = x .+ 0.0
@kernel stable_log_call(w::Vector{Float64}) = begin
    a = logistic.(_log_shift(w))
    y = sum(log.(a))
end
@kernel stable_log_cells(w::Vector{Float64}, x::Vector{Float64}) = begin
    a = _log_shift(w)
    b = _log_shift(x)
    y = plate(a, b) do ai, bi
        p = logistic(ai)
        bi * log(p)
    end
end
@kernel stable_log_entry(w::Vector{Float64}, x::Vector{Float64}) = begin
    y = plate(1:2) do k
        p = logistic.(w)
        log(p[k]) * x[k]
    end
end
@kernel stable_log_positions(w::Vector{Float64}, x::Vector{Float64}, ix::Vector{Int}) = begin
    y = plate(x) do xi
        p = logistic.(w)
        xi * sum(log.(p[ix]))
    end
end
@kernel stable_log_selected(w::Vector{Float64}, x::Vector{Float64}, ix::Vector{Int}) = begin
    y = plate(x) do xi
        p = logistic.(w[ix])
        xi * sum(log.(p))
    end
end

@kernel stable_log_signed(w::Vector{Float32}, ix::Vector{Int}) = begin
    p = logistic.(w)
    y = log.(p[ix])
end
@kernel stable_log_first_error(w::Vector{Float32}, ix::Vector{Int}) = begin
    y = plate(ix) do i
        p = logistic.(w)
        l = log(p[i])
        z = log(w[1])
        l + z
    end
end

# Replacing p[ix] by w[ix] would call a different method here.
struct _LogInput <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(w::_LogInput) = size(w.data)
Base.getindex(w::_LogInput, i::Int) = w.data[i]
Base.getindex(::_LogInput, ::Vector{Int}) = error("only the broadcast result is gathered")
@kernel stable_log_custom(w::_LogInput, ix::Vector{Int}) = begin
    p = logistic.(w)
    y = sum(log.(p[ix]))
end

# The operand is a line that the cell names, entries of it, or a reshaped matrix.
@kernel stable_log_named_line(a::Float64, x::Vector{Float64}, s::Vector{Float64}) = begin
    y = plate(s) do si
        eta = a .+ si .* x
        p = logistic.(eta)
        sum(log.(p))
    end
end
@kernel stable_log_gathered_line(a::Float64, x::Vector{Float64}, s::Vector{Float64}, ix::Vector{Int}) = begin
    y = plate(s) do si
        eta = a .+ si .* x
        g = eta[ix]
        p = logistic.(g)
        sum(log.(p))
    end
end
@kernel stable_log_wrapped(X::Matrix{Float64}) = begin
    v = vec(X')
    p = logistic.(v)
    y = sum(log.(p))
end

# The second call overwrites the first call's storage.
const _log_storage = zeros(2)
_log_buffered(x) = copyto!(_log_storage, x)
@kernel stable_log_saved(w::Vector{Float64}, x::Vector{Float64}, ix::Vector{Int}) = begin
    u = _log_buffered(w)
    a = logistic.(u)
    v = _log_buffered(x)
    b = logistic.(v)
    y = sum(log.(a[ix])) + sum(log.(b[ix]))
end

@testset "which operands of a stored logistic are read in its place" begin
    X = [1.0 2.0; 3.0 4.0]
    for x in (X, vec(X'), vec(view(X, :, 1:2)), PermutedDimsArray(X, (2, 1)), view(X', :, 1), view(X, :, [2, 1]))
        @test RK._rw_log_input(x)
    end
    own = _LogInput([1.0, 2.0])
    for x in (own, view(own, 1:2), reshape(own, 2, 1))
        @test !RK._rw_log_input(x)
    end
end

@testset "log of logistic through plates, calls and indices" begin
    w, x, ix = [-800.0, -1.0], [1.0, 2.0], [1, 2, 1]
    logs = _log_sigmoid.(w)
    for prep in _STABLE_REWRITE_PREPARERS
        likelihood = prep(stable_log_plate)
        mu = _log_predictor.(w)
        @test _close(likelihood(w), sum(_log_sigmoid, mu))
        @test _vgradient(likelihood, w) ≈ 2 .* logistic.(-mu)
        @test _close(prep(stable_log_readers)(w), sum(_log_sigmoid, mu) + sum(mu))
        @test _close(prep(stable_log_call)(w), sum(logs))
        cells = prep(stable_log_cells)
        @test all(_close.(cells(w, x), x .* logs))
        @test isempty(cells(Float64[], Float64[]))
        @test all(_close.(prep(stable_log_entry)(w, x), x .* logs))
        for kernel in (stable_log_positions, stable_log_selected)
            k = prep(kernel)
            @test all(_close.(k(w, x, ix), x .* sum(logs[ix])))
            @test all(iszero, k(w, x, Int[]))
            @test isempty(k(w, Float64[], [0]))
            @test_throws BoundsError k(w, x, [0])
        end
        a, s = 0.5, [1.0, 2.0]
        lines = [_log_sigmoid.(a .+ si .* w) for si in s]
        @test all(_close.(prep(stable_log_named_line)(a, w, s), sum.(lines)))
        @test all(_close.(prep(stable_log_gathered_line)(a, w, s, ix), [sum(l[ix]) for l in lines]))
        @test _close(prep(stable_log_wrapped)(permutedims(w)), sum(logs))
        @test _close(prep(stable_log_custom)(_LogInput(x), ix), sum(_log_sigmoid, x[ix]))
        @test _close(prep(stable_log_saved)(w, x, ix), sum(logs[ix]) + sum(_log_sigmoid, x[ix]))
        signed = Float32[-800, -1, -0.0, 0.0, 3, 110]
        indices = [2, 5, 4, 3, 6, 1, 1]
        logs32 = prep(stable_log_signed)(signed, indices)
        @test logs32 ≈ -log1pexp.(-signed[indices])
        @test isequal(logs32[5], -0.0f0)
        first_error = prep(stable_log_first_error)
        @test isempty(first_error(signed, Int[]))
        @test_throws BoundsError first_error(signed, [0])
        @test_throws DomainError first_error(signed, [1, 0])
        @test prep(stable_log_plate; simplify = false)(w) == -Inf
    end
end

# With dots, `1 ./ (1 .+ exp.(w))` is the logistic of `-w` for each entry of `w`.
@kernel stable_dotted_sigmoid(x::Vector{Float64}) = begin
    out = sum(log.(1 ./ (1 .+ exp.(-x))))
    return out
end
@kernel stable_dotted_sigmoid_complement(x::Vector{Float64}) = begin
    out = sum(log1p.(-(1 ./ (1 .+ exp.(-x)))))
    return out
end
@kernel stable_dotted_sigmoid_named(x::Vector{Float64}) = begin
    p = 1 ./ (1 .+ exp.(.-x))
    out = sum(log.(p) .+ log1p.(.-p))
    return out
end
@kernel stable_dotted_sigmoid_exponent(x::Vector{Float64}) = begin
    out = sum(log.(1 ./ (1 .+ exp.(2.0 .* x .+ 1.0))))
    return out
end

@testset "the written logistic with dots" begin
    sigmoid(u) = 1 / (1 + exp(-big(u)))
    for (kernel, value, slope) in (
            (stable_dotted_sigmoid, _log_sigmoid, u -> sigmoid(-u)),
            (stable_dotted_sigmoid_complement, u -> _log_sigmoid(-u), u -> -sigmoid(u)),
            (stable_dotted_sigmoid_named, u -> _log_sigmoid(u) + _log_sigmoid(-u), u -> 1 - 2sigmoid(u)),
            (stable_dotted_sigmoid_exponent, u -> _log_sigmoid(-2big(u) - 1), u -> -2sigmoid(2big(u) + 1)))
        for k in map(p -> p(kernel), _STABLE_REWRITE_PREPARERS)
            for x in (-600.0, -40.0, 0.0, 3.0, 34.0, 36.0, 40.0, 700.0)
                @test _close(k([x]), value(x))
                @test _close(only(_vgradient(k, [x])), slope(x))
            end
            @test _close(k([-3.0, 0.5, 40.0]), sum(value, [-3.0, 0.5, 40.0]))
            @test k(Float64[]) == 0
        end
    end
    @test prepare(stable_dotted_sigmoid_complement; simplify = false)([40.0]) == -Inf
end

# The quotient under a name is not computed where only its logarithm is read.
@kernel stable_dotted_sigmoid_unread(x::Vector{Float64}) = begin
    p = 1 ./ (1 .+ exp.(.-(2.0 .* x .+ 1.0)))
    out = sum(log.(p))
    return out
end
# What it throws stays: for arrays whose lengths do not match, or for entries that are matrices.
@kernel stable_dotted_sigmoid_flag(x::Vector{Float64}, y::Vector{Float64}, flag::Bool) = begin
    out::Float64 = begin
        p = 1 ./ (1 .+ exp.(.-(2.0 .* x .+ y)))
        flag ? sum(log.(p)) : 7.0
    end
    return out
end
@kernel stable_dotted_sigmoid_unread_block(z, x::Vector{Float64}) = begin
    out::Float64 = begin
        p = 1 ./ (1 .+ exp.(z))
        sum(log.(exp.(x)))
    end
    return out
end
@kernel stable_dotted_sigmoid_unread_product(z, x::Vector{Float64}) = begin
    out::Float64 = begin
        p = 1 ./ (1 .+ exp.(2 .* z))
        sum(log.(exp.(x)))
    end
    return out
end
@kernel stable_dotted_sigmoid_two_arrays(x::Vector{Float64}, y::Vector{Float64}) = begin
    out::Float64 = begin
        t = 0.0
        for i in 1:2
            p = 1 ./ (1 .+ exp.(x .+ y))
            i > 2 && (t += sum(log.(p)))
            t += sum(log.(exp.(x)))
        end
        t
    end
    return out
end
# Beside both logarithms the array in the exponent is made once, and the quotient not at all.
@kernel stable_dotted_sigmoid_both(x::Vector{Float64}) = begin
    p = 1 ./ (1 .+ exp.(-x))
    out = sum(0.25 .* log.(p) .+ 0.75 .* log1p.(.-p))
    return out
end
const _SIGMOID_CALLS = Ref(0)
_counted_double(x) = (_SIGMOID_CALLS[] += 1; 2 .* x)
@kernel stable_dotted_sigmoid_counted(x::Vector{Float64}) = begin
    p = 1 ./ (1 .+ exp.(-_counted_double(x)))
    out = sum(0.25 .* log.(p) .+ 0.75 .* log1p.(.-p))
    return out
end
@kernel stable_logistic_counted(x::Vector{Float64}) = begin
    p = logistic.(_counted_double(x))
    out = sum(0.25 .* log.(p) .+ 0.75 .* log1p.(.-p))
    return out
end
# Julia has no `-x` of a tuple, and has `.-x`.
@kernel stable_dotted_sigmoid_minus(x) = begin
    p = 1 ./ (1 .+ exp.(-x))
    out = sum(log.(p))
    return out
end
@kernel stable_dotted_sigmoid_dotted_minus(x) = begin
    p = 1 ./ (1 .+ exp.(.-x))
    out = sum(log.(p))
    return out
end
# One named probability stands in the exponent of the next.
@kernel stable_logistic_nested(x::Vector{Float64}) = begin
    p = logistic.(_counted_double(x))
    t = logistic.(_counted_double(p))
    out = sum(log1p.(.-p)) + sum(log1p.(.-t)) + sum(p)
    return out
end
@testset "the written logistic with dots, of which both logarithms are read" begin
    x = collect(range(-50.0, 50.0; length = 1000))
    exact(x) = sum(u -> _log_sigmoid(u) / 4 + 3 * _log_sigmoid(-u) / 4, big.(x))
    for p in _STABLE_REWRITE_PREPARERS
        k = p === prepare ? p(stable_dotted_sigmoid_both) : p(stable_dotted_sigmoid_both, x)
        value = k(x)
        k(x)
        @test _close(value, exact(x))
        # The array `-x` and the array of the sum, or none.
        @test @allocated(k(x)) < 2.5 * sizeof(x)
        k = p === prepare ? p(stable_dotted_sigmoid_counted) : p(stable_dotted_sigmoid_counted, x)
        _SIGMOID_CALLS[] = 0
        value = k(x)
        @test _SIGMOID_CALLS[] == 1
        @test _close(value, exact(2x))
        k = p === prepare ? p(stable_logistic_counted) : p(stable_logistic_counted, x)
        _SIGMOID_CALLS[] = 0
        value = k(x)
        @test _SIGMOID_CALLS[] == 1
        @test _close(value, exact(2x))
    end
    nested(x) = sum(u -> (v = 1 / (1 + exp(-2u)); _log_sigmoid(-2u) + _log_sigmoid(-2v) + v), big.(x))
    for p in _STABLE_REWRITE_PREPARERS
        k = p === prepare ? p(stable_logistic_nested) : p(stable_logistic_nested, x)
        for input in (x, reverse(x) .+ 0.5)
            _SIGMOID_CALLS[] = 0
            value = k(input)
            @test _SIGMOID_CALLS[] == 2
            @test _close(value, nested(input))
        end
    end
    @test_throws MethodError prepare(stable_dotted_sigmoid_minus)((0.5, 40.0))
    @test prepare(stable_dotted_sigmoid_dotted_minus)((0.5, 40.0)) ≈ log(1 / (1 + exp(-0.5))) rtol = 1e-14
    @test prepare(stable_dotted_sigmoid_minus)([0.5, 40.0]) ≈ log(1 / (1 + exp(-0.5))) rtol = 1e-14
end
# An index vector that can refuse to be read.
struct GatedIndex <: AbstractVector{Int}
    open::Base.RefValue{Bool}
end
Base.size(::GatedIndex) = (2,)
Base.getindex(v::GatedIndex, i::Int) = v.open[] ? i : throw(ArgumentError("not open"))
@testset "the written logistic with dots, of which only the logarithm is read" begin
    x = collect(range(-3.0, 3.0; length = 1000))
    for p in _STABLE_REWRITE_PREPARERS
        k = p === prepare ? p(stable_dotted_sigmoid_unread) : p(stable_dotted_sigmoid_unread, x)
        value = k(x)
        k(x)
        @test _close(value, sum(_log_sigmoid, 2big.(x) .+ 1))
        # One array, of the logarithms, or none.
        @test @allocated(k(x)) < 1.5 * sizeof(x)
    end
    k = prepare(stable_dotted_sigmoid_two_arrays)
    @test k([0.5, 1.0], [1.0, 2.0]) == 3.0
    @test_throws DimensionMismatch k([0.5, 1.0], [1.0, 2.0, 3.0])
    k = prepare(stable_dotted_sigmoid_flag)
    @test k([0.5, 1.0], [1.0, 2.0], false) == 7.0
    @test_throws DimensionMismatch k([0.5, 1.0], [1.0, 2.0, 3.0], false)
    k = prepare(stable_dotted_sigmoid_unread_block)
    @test k([0.5, 1.0], [0.5, 1.0]) == 1.5
    A = [0.1 0.2; 0.3 0.4]
    @test_throws MethodError k([A, A], [0.5, 1.0])
    @test_throws MethodError k(Ref(A), [0.5, 1.0])
    # Numbers whose arithmetic can throw.
    k = prepare(stable_dotted_sigmoid_unread_product)
    @test k([1//1], [0.5, 1.0]) == 1.5
    @test_throws OverflowError k([typemax(Int)//1], [0.5, 1.0])
    @test_throws UndefRefError k(Vector{Real}(undef, 1), [0.5, 1.0])
    # A broadcast that is not computed yet, of a function that can throw.
    k = prepare(stable_dotted_sigmoid_unread_block)
    @test k(Base.broadcasted(sqrt, [4.0]), [0.5, 1.0]) == 1.5
    @test_throws DomainError k(Base.broadcasted(sqrt, [-1.0]), [0.5, 1.0])
    @test_throws MethodError k(Base.broadcasted(-, [1.0], [1.0], [1.0]), [0.5, 1.0])
    # Places without a number, and a view whose index is read from an array of a package's own.
    @test_throws UndefRefError k(Ref{Union{}}(), [0.5, 1.0])
    @test_throws UndefRefError k(Vector{Union{}}(undef, 1), [0.5, 1.0])
    @test_throws UndefRefError k(view(Vector{Union{}}(undef, 1), 1:1), [0.5, 1.0])
    @test k(Union{}[], [0.5, 1.0]) == 1.5
    gate = GatedIndex(Ref(true))
    z = view([1.0, 2.0], gate)
    @test k(z, [0.5, 1.0]) == 1.5
    gate.open[] = false
    @test_throws ArgumentError k(z, [0.5, 1.0])
    # A view with an index of Julia's own is as plain as the array.
    for z in (view([1.0, 2.0], 1:2), view([1.0, 2.0], :), view([1.0, 2.0], [2, 1]), view([1.0 2.0; 3.0 4.0], 2, :), view([1.0, 2.0], 2:-1:1))
        @test k(z, [0.5, 1.0]) == 1.5
        @test RK._rw_plain_entries(z)
    end
end

# The exponent has the type and the minus it is written with: `-UInt8(1)` is 255, and
# `-typemin(Int64)` is `typemin(Int64)`.
for T in (UInt8, UInt32, Int8, Int64, Bool)
    @eval @kernel $(Symbol(:whole_sigmoid_, T))(q::Vector{$T}) = begin
        a = log(1 / (1 + exp(q[1])))
        b = log(1 / (1 + exp(-q[1])))
        c = log1p(-(1 / (1 + exp(q[1]))))
        d = log1p(-(1 / (1 + exp(-q[1]))))
        numbers = (a, b, c, d)
        e = log.(1 ./ (1 .+ exp.(q)))
        f = log.(1 ./ (1 .+ exp.(.-q)))
        g = log1p.(.-(1 ./ (1 .+ exp.(q))))
        h = log1p.(-(1 ./ (1 .+ exp.(-q))))
        out = (numbers, e, f, g, h)
        return out
    end
end
# `log(1 / (1 + exp(w)))` of the number `w`, and `log1p(-1 / (1 + exp(w)))`.
_log_written(w) = w > 1000 ? -Float64(w) : Float64(-log1p(exp(big(w))))
_log1p_written(w) = w < -1000 ? Float64(w) : Float64(-log1p(exp(-big(w))))

@testset "the written logistic of a whole number, $T" for T in (UInt8, UInt32, Int8, Int64, Bool)
    for k in map(p -> p(getfield(@__MODULE__, Symbol(:whole_sigmoid_, T))), _STABLE_REWRITE_PREPARERS),
        q in (T[1, 0], T[typemin(T), typemax(T)])
        numbers, e, f, g, h = k(q)
        @test all(_close.(numbers, (_log_written(q[1]), _log_written(-q[1]), _log1p_written(q[1]), _log1p_written(-q[1]))))
        @test e isa Vector{Float64} && all(_close.(e, _log_written.(q)))
        @test f isa Vector{Float64} && all(_close.(f, _log_written.(.-q)))
        @test g isa Vector{Float64} && all(_close.(g, _log1p_written.(q)))
        @test h isa Vector{Float64} && all(_close.(h, _log1p_written.(.-q)))
    end
end

# `exp` of a whole number is a `Float64`, also beside a literal of 32 bits.
for T in (UInt8, Int8, Bool)
    @eval @kernel $(Symbol(:whole_sigmoid_beside_, T))(q::Vector{$T}) = begin
        a = log(1.0f0 / (1.0f0 + exp(q[1])))
        b = log1p(-(1.0f0 / (1 + exp(-q[1]))))
        numbers = (a, b)
        c = log.(1.0f0 ./ (1.0f0 .+ exp.(q)))
        d = log1p.(-(1.0f0 ./ (1.0f0 .+ exp.(q))))
        e = log.(1 ./ (1.0f0 .+ exp.(.-q)))
        f = log.(1.0f0 ./ (1 .+ exp.(q)))
        g = plate(q) do v
            log(1.0f0 / (1.0f0 + exp(v)))
        end
        out = (numbers, c, d, e, f, g)
        return out
    end
end

@testset "the written logistic of a whole number beside a literal of 32 bits, $T" for T in (UInt8, Int8, Bool)
    for k in map(p -> p(getfield(@__MODULE__, Symbol(:whole_sigmoid_beside_, T))), _STABLE_REWRITE_PREPARERS)
        q = T[1, 0]
        numbers, c, d, e, f, g = k(q)
        @test numbers isa Tuple{Float64,Float64} && all(_close.(numbers, (_log_written(q[1]), _log1p_written(-q[1]))))
        for (got, value) in ((c, _log_written.(q)), (d, _log1p_written.(q)), (e, _log_written.(.-q)),
                             (f, _log_written.(q)), (g, _log_written.(q)))
            @test got isa Vector{Float64} && all(_close.(got, value))
        end
    end
end

# The same for the other forms the pass knows, beside plain Julia. `y` has 32 bits as well.
const _WHOLE_EXPONENTS = (
    :(1.0f0 - exp(v)), :(exp(v) - 1.0f0), :(1.0f0 - logistic(v)), :(log(1.0f0 + exp(v))), :(log(1.0f0 * exp(v))),
    :(log(1.0f0 * logistic(v))), :(log(1.0f0 - logistic(v))), :(log(1.0f0 - exp(w))), :(y / (1.0f0 * exp(v))), :(log(exp(v) + exp(y))),
    :(log1p(exp(v))), :(y / exp(v)), :(exp(v)^2), :(sqrt(exp(v))))
_with_dots(x) = get((; v = :vs, w = :ws, y = :ys), x isa Symbol ? x : :none, x)
_with_dots(x::Expr) = Base.isbinaryoperator(x.args[1]) ? Expr(:call, Symbol(:., x.args[1]), map(_with_dots, x.args[2:end])...) :
    Expr(:., x.args[1], Expr(:tuple, map(_with_dots, x.args[2:end])...))
for T in (Int64, Int8, UInt8, Bool, Float32), (i, form) in enumerate(_WHOLE_EXPONENTS)
    # `w` is negative, for `log(1 - exp(w))`.
    W = T === UInt8 || T === Bool ? Int8 : T
    @eval $(Symbol(:whole_exponent_plain_, T, i))(v, w, y) = $form
    @eval @kernel $(Symbol(:whole_exponent_, T, i))(vs::Vector{$T}, ws::Vector{$W}, ys::Vector{Float32}) = begin
        v = vs[1]
        w = ws[1]
        y = ys[1]
        number = $form
        entries = $(_with_dots(form))
        cells = plate(vs, ws, ys) do v, w, y
            $form
        end
        out = (number, entries, cells)
        return out
    end
end
@testset "a whole-number exponent beside a literal of 32 bits, $T" for T in (Int64, Int8, UInt8, Bool, Float32)
    vs, ys = T[1, 0, 1], Float32[0.5, 2, 3]
    ws = (T === UInt8 || T === Bool ? Int8 : T)[-1, -2, -3]
    @testset "$form with $p" for (i, form) in enumerate(_WHOLE_EXPONENTS), p in _STABLE_REWRITE_PREPARERS
        # The type is Julia's. The number is that of 64 bits: `exp(y)` of 32 bits rounds inside a sum.
        plain = getfield(@__MODULE__, Symbol(:whole_exponent_plain_, T, i))
        F = eltype(plain.(vs, ws, ys))
        exact = F.(plain.(Float64.(vs), Float64.(ws), Float64.(ys)))
        number, entries, cells = p(getfield(@__MODULE__, Symbol(:whole_exponent_, T, i)))(vs, ws, ys)
        @test (typeof(number), typeof(entries), typeof(cells)) === (F, Vector{F}, Vector{F})
        @test number ≈ exact[1] rtol = 8eps(F)
        @test entries ≈ exact rtol = 8eps(F)
        @test cells ≈ exact rtol = 8eps(F)
    end
end

@kernel sigmoid_of_tuple(q::Tuple{Float64,Float64}) = begin
    out = log.(1 ./ (1 .+ exp.(q)))
    return out
end
@kernel sigmoid_complement_of_tuple(q::Tuple{Float64,Float64}) = begin
    out = log1p.(.-(1 ./ (1 .+ exp.(.-q))))
    return out
end
# `-(1//2)` of unsigned numbers throws, where the program writes it.
@kernel sigmoid_of_rational(q::Vector{Rational{UInt8}}) = begin
    out = log.(1f0 ./ (1f0 .+ exp.(q)))
    return out
end
@kernel sigmoid_complement_of_rational(q::Vector{Rational{UInt8}}) = begin
    out = log1p.(.-(1 ./ (1 .+ exp.(q))))
    return out
end
@kernel sigmoid_of_minus_rational(q::Vector{Rational{UInt8}}) = begin
    out = log.(1 ./ (1 .+ exp.(.-q)))
    return out
end
@testset "the written logistic of a rational number" begin
    q = Rational{UInt8}[1//2]
    for p in _STABLE_REWRITE_PREPARERS
        out = p(sigmoid_of_rational)(q)
        @test out isa Vector{Float64} && _close(only(out), _log_written(0.5))
        @test _close(only(p(sigmoid_complement_of_rational)(q)), _log1p_written(0.5))
        @test_throws OverflowError p(sigmoid_of_minus_rational)(q)
    end
end
# A tuple has no minus of its own.
@kernel sigmoid_minus_of_tuple(q::Tuple{Float64,Float64}) = begin
    out = log1p.(-(1 ./ (1 .+ exp.(q))))
    return out
end
@kernel sigmoid_minus_of_named_tuple(q::Tuple{Float64,Float64}) = begin
    s = 1 ./ (1 .+ exp.(2.0 .* q))
    out = log1p.(-s)
    return out
end
@kernel sigmoid_of_ref(q::Base.RefValue{Float64}) = begin
    out = log.(1 ./ (1 .+ exp.(q)))
    return out
end
@kernel sigmoid_of_entries(A::Matrix{Float64}) = begin
    out = log.(1 ./ (1 .+ exp.(-A)))
    return out
end
# Of a matrix, `exp` is the matrix exponential, also of the one matrix in a `Ref`.
@kernel sigmoid_of_matrix(A::Matrix{Float64}) = begin
    out = log.(1 ./ (1 .+ exp(-A)))
    return out
end
@kernel sigmoid_of_matrix_in_ref(q::Base.RefValue{Matrix{Float64}}) = begin
    e = exp.(q)
    out = log.(1 ./ (1 .+ e))
    return out
end
@kernel sigmoid_of_minus_in_ref(q::Base.RefValue{Matrix{Float64}}) = begin
    v = .-q
    out = log.(1 ./ (1 .+ exp.(v)))
    return out
end
# Julia adds no matrix to a number.
@kernel sigmoid_of_matrix_sum(A::Matrix{Float64}) = begin
    out = log.(1 ./ (1 + exp(-A)))
    return out
end

@testset "the written logistic of a tuple, a Ref and a matrix" begin
    A = [0.1 0.2; 0.3 0.4]
    for p in _STABLE_REWRITE_PREPARERS
        @test all(_close.(p(sigmoid_of_tuple)((1.0, 40.0)), (_log_written(1), _log_written(40))))
        @test all(_close.(p(sigmoid_complement_of_tuple)((1.0, 40.0)), (_log1p_written(-1), _log1p_written(-40))))
        @test_throws MethodError p(sigmoid_minus_of_tuple)((1.0, 2.0))
        @test_throws MethodError p(sigmoid_minus_of_named_tuple)((1.0, 2.0))
        @test _close(p(sigmoid_of_ref)(Ref(40.0)), _log_written(40))
        @test p(sigmoid_of_entries)(A) ≈ log.(1 ./ (1 .+ exp.(-A))) rtol = 1e-14
        @test p(sigmoid_of_matrix)(A) ≈ log.(1 ./ (1 .+ exp(-A))) rtol = 1e-14
        @test p(sigmoid_of_matrix_in_ref)(Ref(A)) ≈ log.(1 ./ (1 .+ exp(A))) rtol = 1e-14
        @test p(sigmoid_of_minus_in_ref)(Ref(A)) ≈ log.(1 ./ (1 .+ exp.(-A))) rtol = 1e-14
        @test_throws MethodError p(sigmoid_of_matrix_sum)(A)
    end
end

# A reactive state knows the types of a recipe's operands. Where they do not tell, as for
# `q` without a type, it asks when it runs.
@kernel sigmoid_minus_of_vector(q::Vector{Float64}) = begin
    out = log1p.(-(1 ./ (1 .+ exp.(q))))
end
@kernel sigmoid_minus_of_any(q) = begin
    out = log1p.(-(1 ./ (1 .+ exp.(q))))
end

@testset "a reactive state of the written logistic" begin
    state(k, q) = _reactive_value(prepare_reactive(k), k.out, q)
    @test all(_close.(state(sigmoid_minus_of_vector, [-40.0, 0.5]), _log1p_written.([-40.0, 0.5])))
    @test all(_close.(state(sigmoid_minus_of_any, [-40.0, 0.5]), _log1p_written.([-40.0, 0.5])))
    @test_throws MethodError state(sigmoid_minus_of_tuple, (1.0, 2.0))
    @test_throws MethodError state(sigmoid_minus_of_any, (1.0, 2.0))
end

@kernel logistic_minus(x) = begin
    out = log1p.(-logistic.(x))
end
@kernel exponential_minus(x::Tuple{Float64,Float64}) = begin
    out = log1p.(-exp.(-2 .* x))
end
@kernel exponential_matrix_minus(x::Tuple{Matrix{Float64}}) = begin
    out = log1p.(-exp.(x))
end
@kernel logistic_dotted_minus(x::Tuple{Float64,Float64}) = begin
    out = log1p.(.-logistic.(x))
end
@kernel logistic_odds_minus(x) = begin
    p = logistic.(x)
    out = log.(p) .- log1p.(-p)
    return out
end
@kernel unread_logistic(m::Vector{Matrix{Float64}}, x::Vector{Float64}) = begin
    out::Float64 = begin
        p = logistic.(m)
        sum(log.(exp.(x)))
    end
end
@kernel unread_exponential(m::Vector{Matrix{Float64}}, x::Vector{Float64}, take::Bool) = begin
    out::Float64 = begin
        if take
            e = exp.(m)
        end
        sum(log.(exp.(x)))
    end
end

# The abstract element type forces materialization of the unread broadcast.
mutable struct CountedLogistic
    calls::Int
end
function Base.Broadcast.broadcasted(::typeof(logistic), x::CountedLogistic)
    x.calls += 1
    Base.Broadcast.broadcasted(logistic, Real[0.0])
end
function Base.Broadcast.broadcasted(::typeof(logistic), t::Tuple{CountedLogistic})
    x = only(t)
    x.calls += 1
    [x.calls == 1 ? 0.25 : 0.75]
end
# A tuple operand whose broadcast produces a vector with a unary minus.
struct VectorResult <: Function end
Base.Broadcast.broadcasted(::VectorResult, t::Tuple) = collect(t)

@testset "errors in dotted logarithms" begin
    method_error(f, args...) = try
        f(args...)
        nothing
    catch e
        e isa MethodError || rethrow()
        e
    end
    # Julia negates an array as a whole, but a tuple only entry by entry.
    t = (1.0, 40.0)
    x = collect(t)
    @test_throws MethodError -logistic.(t)
    @test_throws MethodError -exp.(-2 .* t)
    expected = LogExpFunctions.log1mlogistic.(t)
    # Rewriting the sum must preserve errors in earlier, unread statements.
    m = [zeros(2, 3)]
    @test_throws MethodError logistic.(m)
    @test_throws DimensionMismatch exp.(m)
    for p in _STABLE_REWRITE_PREPARERS
        for (kernel, operand) in ((logistic_minus, logistic.(t)), (exponential_minus, exp.(-2 .* t)),
                                  (logistic_odds_minus, logistic.(t)))
            err = method_error(p(kernel), t)
            @test err isa MethodError && err.f === (-) && err.args == (operand,)
        end
        @test method_error(p(logistic_minus), (only(m),)).f === logistic
        @test_throws DimensionMismatch p(exponential_matrix_minus)((only(m),))
        @test all(isapprox.(p(logistic_dotted_minus)(t), expected))
        @test p(logistic_minus)(x) ≈ collect(expected)
        odds = p(logistic_odds_minus)
        @test odds(x) ≈ x
        counted_entry = CountedLogistic(0)
        @test only(odds((counted_entry,))) ≈ log(0.25) - log1p(-0.25)
        @test counted_entry.calls == 1
        unread = p(unread_logistic)
        @test method_error(unread, m, x).f === logistic
        @test unread(Matrix{Float64}[], x) ≈ sum(x)
        k = p(unread_exponential)
        @test k(m, x, false) ≈ sum(x)
        @test_throws DimensionMismatch k(m, x, true)
    end
    state = prepare_reactive(logistic_minus)
    @test _reactive_value(state, logistic_minus.out, x) ≈ collect(expected)
    @test_throws MethodError _reactive_value(state, logistic_minus.out, t)
    # A source backend can see a tuple, or know too little about the
    # operand to rule one out. Keep the stable form in the latter case.
    bc = GlobalRef(Base.Broadcast, :broadcasted)
    mat = GlobalRef(Base.Broadcast, :materialize)
    lg = GlobalRef(LogExpFunctions, :logistic)
    ast = :((x,) -> begin
        $mat($bc(log1p, -($mat($bc($lg, x)))))
    end)
    rewritten(T) = RK._stable_rewrites(ast, (); parts = false, asks = Dict{Symbol,Any}(:x => T))
    @test_throws MethodError Base.invokelatest(eval(rewritten(typeof(t))), t)
    @test Base.invokelatest(eval(rewritten(Any)), x) ≈ collect(expected)

    counted = :((x,) -> begin
        p = $mat($bc($lg, x))
        log(exp(1.0))
    end)
    counter = CountedLogistic(0)
    @test Base.invokelatest(eval(RK._stable_rewrites(counted, ())), counter) ≈ 1.0
    @test counter.calls == 1

    probabilities = (0.25, 0.75)
    arg = RK._rw_negatable(probabilities, VectorResult())
    literal(h) = Base.materialize(RK._native_broadcasted(h, RK._RwFn(VectorResult()), arg))
    v = collect(probabilities)
    @test literal(RK._rk_log1p_neg_of) == log1p.(-v)
    @test literal(RK._rk_log_odds_of) == log.(v) .- log1p.(-v)
end

# Both a user-defined scale and a local conversion can produce an array
# whose entries have a throwing matrix exponential.
struct MatrixEntries <: AbstractVector{Matrix{Float64}}
    data::Vector{Float64}
end
Base.size(x::MatrixEntries) = size(x.data)
Base.getindex(x::MatrixEntries, i::Int) = fill(x.data[i], 2, 3)
Base.convert(::Type{MatrixEntries}, x::Vector{Float64}) = MatrixEntries(x)
struct MatrixScale <: Number end
Base.Broadcast.broadcasted(::typeof(*), ::MatrixScale, x::Vector{Float64}) = MatrixEntries(x)

@testset "when an unread exponential needs no broadcast" begin
    bc = GlobalRef(RK, :_native_broadcasted)
    mat = GlobalRef(RK, :_native_broadcast_materialize)
    times = GlobalRef(Base, :*)
    exponential = GlobalRef(Base, :exp)
    # Use the same expression object at different sites.
    ex = :($mat($bc($exponential, x)))
    scale(c) = :($mat($bc($times, $c, q)))
    program(T, statements...) = RK._stable_rewrites(:((q::$T, m) -> begin
        $(statements...)
        e = $ex
        log(exp(1.0))
    end), ())
    q = [1.0]
    m = MatrixScale() .* q
    @test_throws DimensionMismatch exp.(m)
    for T in (Vector{Float32}, Vector{Float64})
        dense = program(T, :(x = $(scale(2))), :(y = x), :(y[1] = 3.0))
        @test _calls_to(RK._native_broadcasted, dense) == 1
        @test Base.invokelatest(eval(dense), T(q), m) ≈ 1.0
    end
    for guarded in (program(typeof(q), :(x = $(scale(QuoteNode(MatrixScale()))))),
                    program(typeof(q), :(local x::$MatrixEntries), :(x = $(scale(2)))),
                    program(typeof(q), :(x = $(scale(2))), :(x = m)),
                    program(typeof(q), :(x = $(scale(2))), :(let; x = m; end)))
        @test_throws DimensionMismatch Base.invokelatest(eval(guarded), q, m)
    end
    separate = :((q::$(typeof(q)), m) -> begin
        a = let x = q
            first_exp = $ex
            1.0
        end
        b = let x = m
            second_exp = $ex
            2.0
        end
        log(exp(a + b))
    end)
    both = RK._stable_rewrites(separate, ())
    @test _calls_to(RK._native_broadcasted, both) == 1
    @test_throws DimensionMismatch Base.invokelatest(eval(both), q, m)
end

struct CountedConversion
    data::Vector{Float64}
end
const conversions = Ref(0)
function Base.convert(::Type{CountedConversion}, data::Vector{Float64})
    conversions[] += 1
    CountedConversion(data)
end

@testset "an unread assignment still converts its value" begin
    bc = GlobalRef(RK, :_native_broadcasted)
    mat = GlobalRef(RK, :_native_broadcast_materialize)
    times = GlobalRef(Base, :*)
    exponential = GlobalRef(Base, :exp)
    function converted(T, rhs, last = false)
        store = :(e = $rhs)
        result = :(log(exp(1.0)))
        statements = last ? (result, store) : (store, result)
        ast = :((x::$(Vector{Float64}),) -> begin
            local e::$T
            $(statements...)
        end)
        rewritten = RK._stable_rewrites(ast, ())
        @test rewritten !== ast
        eval(rewritten)
    end
    plain = :($mat($bc($exponential, x)))
    fused = :($mat($bc($exponential, $bc($times, 2, x))))
    for rhs in (plain, fused)
        for T in (Vector{Int}, :(Vector{Int}))
            f = converted(T, rhs)
            @test_throws InexactError Base.invokelatest(f, [0.5])
            @test Base.invokelatest(f, [0.0]) ≈ 1
            @test Base.invokelatest(f, Float64[]) ≈ 1
        end
    end
    # Even a bare name needs the conversion. Julia returns the unconverted
    # RHS of the final assignment.
    for (rhs, value) in ((:x, 0.0), (plain, 1.0), (fused, 1.0)), last in (false, true)
        f = converted(CountedConversion, rhs, last)
        conversions[] = 0
        @test Base.invokelatest(f, [0.0]) ≈ (last ? [value] : 1.0)
        @test conversions[] == 1
    end
end

@testset "a declaration that keeps its value is no read" begin
    V = Vector{Float64}
    call(f, args...) = Expr(:call, GlobalRef(Base, f), args...)
    dotted(f, args...) = Expr(:call, GlobalRef(RK, :_native_broadcast_materialize),
        Expr(:call, GlobalRef(RK, :_native_broadcasted), GlobalRef(Base, f), args...))
    for rhs in (dotted(:exp, :x), :(let v = x; $(dotted(:exp, :v)) end))
        # Whether the rewritten program still assigns an unread `e::T`.
        function assigns(T)
            ast = :((x::$V,) -> begin
                local e::$T
                e = $rhs
                log(exp(1.0))
            end)
            rewritten = RK._stable_rewrites(ast, ())
            @test Base.invokelatest(eval(rewritten), [0.0]) ≈ 1
            haskey(RK._rw_count!(Dict{Symbol,Int}(), rewritten.args[2]), :e)
        end
        @test !assigns(V) && !assigns(AbstractVector{Float64})
        @test assigns(Vector{Float32}) && assigns(Vector{Real}) && assigns(:(Vector{Float64}))
        # Of `p::P = exp.(x); s::S = sum(p)`, the names whose declaration keeps the value.
        function kept(P, S, more...)
            body = Expr(:block, :(local p::$P), :(p = $rhs), :(local s::$S), :(s = $(call(:sum, :p))), more...)
            RK._rw_plain_locals(RK._rw_declared!(Pair{Symbol,Any}[], body), RK._rw_count!(Dict{Symbol,Int}(), body),
                RK._RwTypes(body, Dict{Symbol,Any}(:x => V)))
        end
        @test kept(V, Float64) == Set([:p, :s])
        @test kept(V, Float32) == Set([:p])
        # The sum reads what the declaration has made of `p`.
        @test kept(Vector{Float32}, Float32) == Set([:s])
        @test isempty(kept(Vector{Float32}, Float64))
        # Assigned or declared twice, `p` has no type that the sum could read.
        @test isempty(kept(V, Float64, :(p = x))) && isempty(kept(V, Float64, :(local p::$V)))
    end
end

# Beside a plate, `prepare` declares each typed value on a line of its own. What nothing
# reads after the rewrites goes as it does without a type.
@kernel declared_odds(x::Vector{Float64}, y::Vector{Float64}) = begin
    p::Vector{Float64} = logistic.(x)
    a::Float64 = sum(log.(p) .- log1p.(-p))
    cells = plate(y, x) do yi, xi
        yi * xi
    end
    z::Float64 = a + sum(cells)
end
@kernel undeclared_odds(x::Vector{Float64}, y::Vector{Float64}) = begin
    p = logistic.(x)
    a = sum(log.(p) .- log1p.(-p))
    cells = plate(y, x) do yi, xi
        yi * xi
    end
    z::Float64 = a + sum(cells)
end
@kernel declared_stored(x::Vector{Float64}, y::Vector{Float64}) = begin
    p::Vector{Float64} = logistic.(x)
    a::Float64 = sum(log.(p))
    cells = plate(y, x) do yi, xi
        yi * xi
    end
    z::Float64 = a + sum(cells)
end
@kernel undeclared_stored(x::Vector{Float64}, y::Vector{Float64}) = begin
    p = logistic.(x)
    a = sum(log.(p))
    cells = plate(y, x) do yi, xi
        yi * xi
    end
    z::Float64 = a + sum(cells)
end
@kernel declared_log_sum(u::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    p::Vector{Float64} = exp.(u[1] .+ u[2] .* x)
    s::Float64 = sum(p)
    cells = plate(y) do yi
        yi * u[2]
    end
    out::Float64 = log(s) + sum(cells)
end

@testset "a typed value beside a plate goes as one without a type" begin
    function call_bytes(k::K, x, y) where {K}
        k(x, y); k(x, y)
        @allocated k(x, y)
    end
    x, y = [isodd(i) ? 40.0 : -800.0 for i in 1:1000], fill(0.5, 1000)
    cells = sum(x .* y)
    for (typed, bare, a) in ((declared_odds, undeclared_odds, sum(x)),
                             (declared_stored, undeclared_stored, sum(LogExpFunctions.loglogistic, x)))
        for prepared in _STABLE_REWRITE_PREPARERS
            k, reference = prepared === prepare ? (prepare(typed), prepare(bare)) :
                (prepared(typed, x, y), prepared(bare, x, y))
            @test k(x, y) ≈ a + cells
            @test reference(x, y) ≈ a + cells
            @test call_bytes(k, x, y) <= call_bytes(reference, x, y)
        end
    end
    u = [0.3, 0.7]
    for prepared in _STABLE_REWRITE_PREPARERS
        k = prepared === prepare ? prepare(declared_log_sum) : prepared(declared_log_sum, u, y, y)
        @test k(u, y, y) ≈ log(sum(exp.(0.3 .+ 0.7 .* y))) + 0.7 * sum(y)
    end
end

@kernel named_dense_probability(x::Vector{Float64}) = begin
    p = logistic.(x)
    z = sum(log.(p) .- log1p.(-p))
end
@kernel unread_dense_broadcasts(x::Vector{Float64}) = begin
    z::Float64 = begin
        p = logistic.(x)
        e = exp.(x)
        sum(log.(exp.(x)))
    end
end

@testset "unread broadcasts of checked float vectors" begin
    for spec in (named_dense_probability, unread_dense_broadcasts)
        k = prepare(spec; want = :z)
        @test k([40.0, 800.0]) ≈ 840.0
        @test _calls_to(RK._rw_only_sizes, code_expr(k)) == 0
    end

    # A source backend sees a block inside its program block. Its formals
    # have bare names, with their translated types passed separately.
    view = RK._stable_view(only(plan(unread_dense_broadcasts).recipes))
    function source_counts(T)
        types = Dict{Symbol,Any}(only(view.names) => T)
        body = RK._stable_body(view, view.names, Dict{Symbol,Any}(), types)
        @test body !== nothing
        RK._rw_count!(Dict{Symbol,Int}(), body)
    end
    for T in (Vector{Float32}, Vector{Float64})
        counts = source_counts(T)
        @test !haskey(counts, :p) && !haskey(counts, :e)
    end
    for T in (Any, MatrixEntries, Tuple{Float64})
        counts = source_counts(T)
        @test haskey(counts, :p) && haskey(counts, :e)
    end
    # Neither a shadowed parameter nor a live second use qualifies.
    types = Dict{Symbol,Any}(:x => Vector{Float64}, :m => MatrixEntries)
    shadow = :(let x = m
        e = exp.(x)
        log(exp(1.0))
    end)
    live = :(begin
        e = exp.(x)
        sum(log.(e)) + sum(e)
    end)
    for expr in (shadow, live)
        src = RK._stable_view(expr, [:x, :m], @__MODULE__)
        body = RK._stable_body(src, src.names, Dict{Symbol,Any}(), types)
        @test haskey(RK._rw_count!(Dict{Symbol,Int}(), body), :e)
    end
    # A reactive getter's type dictionary is inferred metadata.
    getter = Expr(:->, Expr(:tuple, view.names...), Expr(:block, RK._stable_lazy(view)))
    inferred = Dict{Symbol,Any}(only(view.names) => Vector{Float64})
    guarded = RK._stable_rewrites(getter, (); asks = inferred)
    @test _calls_to(RK._rw_only_sizes, guarded) == 2

    # The source plan can also have a separate producer of p. Inferred
    # metadata and converting declarations do not establish this proof.
    r = only(plan(named_dense_probability; want = :p).recipes)
    @test RK._stable_droppable(r)
    x, p = only(r.inputs), only(r.outputs)
    declared(v, role) = RK.Value{Vector{Float64}}(v.id, v.name,
        RK._AuthoredDeclaration(Vector{Float64}, role))
    droppable(a, b) = RK._stable_droppable(RK.Recipe(r.id, (a,), (b,), r.op,
        r.cost, r.cse_key, r.effectful, r.source))
    @test !droppable(RK.Value{Vector{Float64}}(x.id, x.name), p)
    @test !droppable(declared(x, :local), p)
    @test !droppable(declared(x, :assigned), p)
    @test !droppable(x, declared(p, :local))
end

# The spellings of a location the samplers' programs give it (snag
# `rk-0-1-409-logis-00ccd623`): the non-allocating program materializes a
# dotted call over a scalar with Base's own `materialize`; the ordinary one
# declares RKPPL's `mu::AbstractVector` as a conversion of a named value; and a
# varying intercept adds a gathered group effect to the predictor.
function _complement_program(params, statements...)
    minus = GlobalRef(Base, :-)
    materialize = GlobalRef(Base.Broadcast, :materialize)
    broadcasted = GlobalRef(Base.Broadcast, :broadcasted)
    Expr(:->, Expr(:tuple, params...), Expr(:block, statements...,
        :(q = $materialize($broadcasted($minus, 1, p))), :(return q)))
end
# Mentions of `f` in a program, as a callee or as the function a dotted call
# applies.
_mentions(f, x) = Int(x isa GlobalRef && RK._rw_resolve(x, @__MODULE__) === f)
_mentions(f, ex::Expr) = ex.head in (:quote, :inert) ? 0 : sum(a -> _mentions(f, a), ex.args; init = 0)
const _rwlg = GlobalRef(LogExpFunctions, :logistic)
const _rwbc = GlobalRef(RK, :_native_broadcasted)
const _rwlazy = GlobalRef(RK, :_cell_array_broadcast)
const _rwas = GlobalRef(RK, :_cell_array_as)

@testset "a complement reads a scalar mean, a declared mean and a gathered predictor" begin
    scalar = RK._stable_rewrites(_complement_program((:u,),
        :(p = $(GlobalRef(Base.Broadcast, :materialize))(
            $(GlobalRef(Base.Broadcast, :broadcasted))($_rwlg, u)))), ())
    @test _mentions(RK._rk_one_minus_of, scalar) == 1
    @test Base.invokelatest(eval(scalar), 40.0) isa Float64
    @test _close(Base.invokelatest(eval(scalar), 40.0), _complement(40.0))
    for T in (AbstractVector, AbstractArray, Vector, Vector{Float64})
        declared = RK._stable_rewrites(_complement_program((:u,),
            :(m = $_rwlazy($_rwbc($_rwlg, u))), :(p = $_rwas($T, m))), ())
        @test _mentions(RK._rk_one_minus_of, declared) == 1
        @test all(_close.(Base.invokelatest(eval(declared), [40.0, -3.0]), _complement.([40.0, -3.0])))
    end
    # A declaration that converts the entries keeps the written complement.
    float32 = RK._stable_rewrites(_complement_program((:u,),
        :(m = $_rwlazy($_rwbc($_rwlg, u))), :(p = $_rwas(Vector{Float32}, m))), ())
    @test _mentions(RK._rk_one_minus_of, float32) == 0
    plus = GlobalRef(Base, :+)
    for gather in (GlobalRef(RK, :_lane_gathered), GlobalRef(RK, :_cell_array_gather))
        gathered = RK._stable_rewrites(_complement_program((:u, :z, :pos),
            :(p = $(GlobalRef(RK, :_native_broadcast_materialize))(
                $_rwbc($_rwlg, $_rwbc($plus, u, $gather(z, pos)))))), ())
        @test _mentions(RK._rk_one_minus_of, gathered) == 1
        z, pos = [0.0, 1.0, -2.0], [1, 2, 3, 1]
        @test all(_close.(Base.invokelatest(eval(gathered), 39.0, z, pos), _complement.(39.0 .+ z[pos])))
        # The gather still raises the error its indexing raises.
        @test_throws BoundsError Base.invokelatest(eval(gathered), 39.0, z, [4])
    end
end

@testset "complement helpers: the literal unless the operand is Real" begin
    @test RK._rk_one_minus_of(1, logistic, 2.5f0) isa Float32
    @test RK._rk_one_minus_of(1.0, logistic, 2.5f0) isa Float64
    @test RK._rk_one_minus_of(1, logistic, 3) isa Float64
    @test RK._rk_one_minus_of(1, exp, 1) isa Float64
    @test RK._rk_one_minus_of(1, logistic, Inf) == 0 && RK._rk_one_minus_of(1, logistic, -Inf) == 1
    @test isnan(RK._rk_one_minus_of(1, logistic, NaN))
    A = [0.2 0.1; 0.1 0.3]
    @test_throws MethodError RK._rk_one_minus_of(1, exp, A)
    @test_throws MethodError 1 - exp(A)
end

# A kernel of a log-magnitude at an exponential (snag
# `measured-the-rem-97a93f3f`): a half-Student prior on positive values
# `exp.(eta)` reads `eta` and computes its `log(nu)` and `log(scale)` once.
const student_t = DistributionKernelSources.student_t
const standard_student_t = DistributionKernelSources.standard_student_t
# The Student-t kernel's logarithm, `log1p(z^2 / nu)`; the law multiplies it by
# a factor that reads only `nu`.
const student_log1p = DistributionKernelSources._student_log1p

@kernel stable_half_student(eta::Vector{Float64}, nu::Float64, location::Float64,
                            scale::Float64) = begin
    lp = plate(eta) do e
        student_t(nu, location, scale).logpdf(exp(e))
    end
    total = sum(lp)
    return total
end
@kernel stable_student_at_exp(u::Float64, nu::Float64) = begin
    total = standard_student_t(nu).logpdf(exp(u))
    return total
end
# Each cell's own `nu`: no parameter part can run before the cells.
@kernel stable_half_student_cell_nu(eta::Vector{Float64}, nus::Vector{Float64}) = begin
    lp = plate(eta, nus) do e, nu
        student_t(nu, 0.0, 1.0).logpdf(exp(e))
    end
    total = sum(lp)
    return total
end
@kernel stable_student_dotted(eta::Vector{Float64}, nu::Float64) = begin
    lp = student_log1p.(nu, exp.(eta))
    total = sum(lp)
    return total
end

# d/de of the kernel at z = exp(e) / s, in BigFloat.
_half_student_slope(e, nu, s) =
    (z2 = exp(2big(e)) / big(s)^2; -(big(nu) + 1) * z2 / (big(nu) + z2))
function _eta_gradient(k, eta, rest...)
    d = zero(eta)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                    Enzyme.Duplicated(copy(eta), d), map(Enzyme.Const, rest)...)
    d
end

@testset "a Student-t kernel at an exponential reads its logarithm" begin
    k = prepare(stable_half_student)
    literal = prepare(stable_half_student; simplify = false)
    code = _code(k)
    @test occursin("_rk_at_exp_std(", code) && occursin("#stable_scale#", code)
    @test !occursin("_student_log1p(", code)
    mid = [-1.0, 0.0, 0.5, 2.0]
    for nu in (1.0, 4.0, Inf), (location, scale) in ((0.0, 1.0), (0.0, 2.5), (0.7, 1.0))
        args = (nu, location, scale)
        @test k(mid, args...) ≈ literal(mid, args...) rtol = 1e-13
        @test _eta_gradient(k, mid, args...) ≈ _eta_gradient(literal, mid, args...) rtol = 1e-12
    end
    # Far tails: every derivative is the stable one, to rounding.
    eta = [-700.0, -300.0, -20.0, 0.0, 20.0, 300.0, 700.0]
    for nu in (1.0, 4.0), scale in (1.0, 2.5)
        g = _eta_gradient(k, eta, nu, 0.0, scale)
        @test all(i -> _close(g[i], _half_student_slope(eta[i], nu, scale); atol = 1e-290),
                  eachindex(eta))
    end
    # Beyond exp's range the rewritten kernel is finite, the literal is not.
    k = prepare(stable_student_at_exp)
    literal = prepare(stable_student_at_exp; simplify = false)
    @test occursin("_rk_at_exp1(", _code(k))
    for nu in (1.0, 3.0)
        @test isfinite(k(800.0, nu)) && literal(800.0, nu) == -Inf
        @test _close(_reverse(k, 800.0, nu)[1], _half_student_slope(800.0, nu, 1.0))
        # The literal overflows. Reverse can skip the zero cotangent at
        # exp(800) or multiply it by Inf. Neither recovers the tail slope.
        literal_slope = _reverse(literal, 800.0, nu)[1]
        @test iszero(literal_slope) || isnan(literal_slope)
        for u in (-800.0, -20.0, 0.3, 20.0, 400.0)
            @test k(u, nu) ≈ literal(u, nu) rtol = 1e-14
        end
    end
    @test k(0.3, Inf) ≈ literal(0.3, Inf) rtol = 1e-14
    # The law's domain guard also applies after the log-magnitude rewrite.
    @test k(0.3, -1.0) == -Inf
    @test all(iszero, _reverse(k, 0.3, -1.0))
    @test prepare(stable_half_student)(mid, -1.0, 0.0, 1.0) == -Inf
    # Per-cell parameters: the literal kernel, whose own work costs less there.
    k = prepare(stable_half_student_cell_nu)
    @test !occursin("_rk_at_exp", _code(k))
    @test k(mid, [1.0, 2.0, 3.0, 4.0]) ≈
          prepare(stable_half_student_cell_nu; simplify = false)(mid, [1.0, 2.0, 3.0, 4.0]) rtol = 1e-13
    # A dotted call computes its part once.
    k = prepare(stable_student_dotted)
    literal = prepare(stable_student_dotted; simplify = false)
    @test occursin("_rk_at_exp_part", _code(k))
    for nu in (1.0, 4.0)
        @test k(mid, nu) ≈ literal(mid, nu) rtol = 1e-13
        @test _eta_gradient(k, mid, nu) ≈ _eta_gradient(literal, mid, nu) rtol = 1e-12
    end
end

@testset "log-magnitude helpers: the literal unless the form applies" begin
    f = student_log1p
    @test RK._rk_at_exp_std1(f, exp, 0.3, 0.0, 2.0, 3.0) ≈ f(3.0, exp(0.3) / 2) rtol = 1e-15
    @test RK._rk_at_exp_std1(f, exp, 0.3, 0.5, 2.0, 3.0) === f(3.0, (exp(0.3) - 0.5) / 2)
    @test RK._rk_at_exp1(f, exp, 0.5f0, 3.0f0) isa Float32
    @test RK._rk_at_exp_part(f, exp, [1.0, 2.0]) === nothing
    p = RK._rk_at_exp_std_part(f, exp, 0.0, 1.0, -1.0)
    @test !p.ok
    @test_throws DomainError RK._rk_at_exp_std(f, exp, 0.3, 0.0, 1.0, p, -1.0)
    @test RK._rk_at_exp_std(f, exp, 0.3, 0.0, 1.0, nothing, 2.0) === f(2.0, exp(0.3) / 1.0)
end

@testset "a definition is live only while its operands have their original values" begin
    # A caller supplied these definitions. Inside the let, held still has its
    # old value but x would give the wrong logarithm. Outside, x is usable again.
    defs = Dict{Symbol,Any}(:held => :(exp(x)), :x => :a)
    ast = :((x, held, y) -> begin
        inside = let x = y
            fresh = exp(x)
            (log(held), log(fresh))
        end
        (inside, log(held))
    end)
    rewritten = RK._stable_rewrites(ast, (), defs)
    @test Base.invokelatest(eval(rewritten), 800.0, Inf, -800.0) == ((Inf, -800.0), 800.0)
    @test defs == Dict(:held => :(exp(x)), :x => :a)

    # The branch may change u. A later definition reading u must register
    # again, and the next assignment must invalidate that definition too.
    ast = :((a, b, change) -> begin
        u = a
        e = exp(u)
        if change
            u = b
        end
        f = exp(u)
        pair = (log(e), log(f))
        u = a
        (pair, log(f))
    end)
    k = eval(RK._stable_rewrites(ast, ()))
    @test Base.invokelatest(k, 800.0, -800.0, true) == ((Inf, -800.0), -Inf)
    @test Base.invokelatest(k, 800.0, -800.0, false) == ((Inf, 800.0), Inf)
end

_cells(body) = Expr(:for, Expr(:(=), :i, Expr(:call, GlobalRef(RK, :_plate_cells),
    Expr(:call, GlobalRef(Base, :CartesianIndices), :ax))), body)

@testset "stable rewrites scale with the number of inlined sources" begin
    # Each source introduces its own binding while earlier results stay in
    # scope. Copying or scanning all definitions at each binding is quadratic
    # (the same scaling check as test_planning_scaling.jl, decision 0v0xrxl).
    for in_plate in (false, true)
        allocated = map((256, 1024)) do n
            body = Expr(:block)
            for i in 1:n
                name, arg = Symbol(:result, i), Symbol(:arg, i)
                push!(body.args, :($name = let $arg = x
                    sin($arg)
                end))
            end
            in_plate && (body = Expr(:block, _cells(body)))
            ast = Expr(:->, Expr(:tuple, :x, :ax), body)
            @test RK._stable_rewrites(ast, ()) === ast
            @allocated RK._stable_rewrites(ast, ())
        end
        @test allocated[2] < 8 * allocated[1]
    end
end

# Per-cell definitions: a name each of two loops assigns once in its cell is
# that cell's definition; one a cell reads before assigning it is carried
# from the previous cell and never is.
@testset "a plate cell's own definitions" begin
    # A conditional assignment may not run, and a let binding is local.
    # Neither makes a later read independent of the previous cell.
    cell = quote
        x = input
        if flag
            y = x
        else
            use(x)
        end
        let z = x
            use(z)
        end
        use(x, y, z)
    end
    writes = RK._RwWrites()
    RK._rw_find_writes!(writes, cell, [:input, :flag])
    counts = RK._rw_cell_counts(cell, Dict{Symbol,Int}(), writes)
    @test counts == Dict(:x => 1, :y => 2, :z => 2)
    own = quote
        y = x[i]
        s = exp(y)
        t = t + log(s)
    end
    ast = Expr(:->, Expr(:tuple, :x, :ax),
               Expr(:block, :(t = 0.0), _cells(own), _cells(copy(own)), :t))
    @test count("_rk_log_of", string(RK._stable_rewrites(ast, ()))) == 2
    carried = quote
        a = exp(b)
        b = x[i]
        t = t + log(a)
    end
    ast = Expr(:->, Expr(:tuple, :x, :ax),
               Expr(:block, :(t = 0.0), :(b = 0.0), _cells(carried), :t))
    @test !occursin("_rk_log_of", string(RK._stable_rewrites(ast, ())))
    # Out of a loop that is not a plate, only the two factors of a division by
    # an exponential are taken; every other call stays where it is.
    ast = :((y, n) -> begin
        t = 0.0
        for k in 1:n
            t = t + y / exp(2.0) + student_log1p(3.0, exp(1.5))
        end
        t
    end)
    rewritten = RK._stable_rewrites(ast, ())
    @test count("#stable_scale#", string(rewritten)) == 2
    @test count("_rk_half_scale", string(rewritten)) == 1
    @test occursin("student_log1p(3.0, exp(1.5))", string(rewritten))
    @test Base.invokelatest(eval(rewritten), 1.0, 3) ≈ 3 * (exp(-2.0) + student_log1p(3.0, exp(1.5)))
end

# A block's value is that of its last statement. The pass takes away an
# assignment whose name nothing reads; where that assignment ends a block whose
# value is read, its right side stays in its place (todo
# `2026-12-25T16-34-55-822-0q4awde`: `exp(::Nothing)` instead of a number).
@kernel block_ends_unread(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        y2 = begin
            y3 = x
        end
        e = exp.(y2)
        sum(log.(e))
    end
end
@kernel block_ends_unread_after_a_step(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        y2 = begin
            z = x .+ 1.0
            y3 = z
        end
        e = exp.(y2)
        sum(log.(e))
    end
end
@kernel block_ends_read_later(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        y2 = begin
            y3 = x
        end
        e = exp.(y2)
        sum(log.(e)) + sum(y3)
    end
end
@kernel block_ends_unread_in_an_arm(q::Vector{Float64}) = begin
    lp::Float64 = begin
        x = 2 .* q
        y2 = if q[1] > 0
            y3 = x
        else
            y4 = -x
        end
        e = exp.(y2)
        sum(log.(e))
    end
end
# The arm took the value of the step before its last one, without an error.
@kernel block_ends_unread_after_a_read_step(q::Vector{Float64}) = begin
    lp::Float64 = begin
        a = q[1]
        z = 5.0
        y = if a > 0
            z = a + 1.0
            t = a
        else
            t2 = -a
        end
        log(exp(y)) + z
    end
end

@testset "a block that ends by assigning a name nothing reads keeps its value" begin
    for (name, kernel, at, value) in (
            ("the block's only statement", block_ends_unread, [0.5, -1.0], -1.0),
            ("after another step", block_ends_unread_after_a_step, [0.5, -1.0], 1.0),
            ("the name is read later", block_ends_read_later, [0.5, -1.0], -2.0),
            ("the arm of a conditional", block_ends_unread_in_an_arm, [0.5, -1.0], -1.0),
            ("the other arm", block_ends_unread_in_an_arm, [-0.5, -1.0], 3.0),
            ("after a step that is read later", block_ends_unread_after_a_read_step, [0.5, -1.0], 2.0),
            ("the arm beside it", block_ends_unread_after_a_read_step, [-0.5, -1.0], 5.5))
        @testset "$name" begin
            for prepared in map(p -> p(kernel), _STABLE_REWRITE_PREPARERS)
                @test prepared(at) ≈ value
            end
            @test prepare(kernel; simplify = false)(at) ≈ value
        end
    end
    # The pass itself: the right side stays where the block's value is read, and
    # goes with its statement where it is not.
    plain(body) = Base.remove_linenums!(body)
    function dropped(body)
        ctx = RK._RwContext((), RK._rw_count!(Dict{Symbol,Int}(), body), Set{Symbol}(), Ref(0), false,
                            RK._RwLoop[], true, false, Any[], nothing)
        while RK._rw_drop_dead!(body, ctx, RK._rw_reads!(Dict{Symbol,Int}(), body))
        end
        plain(body)
    end
    @test dropped(:(begin y = begin t = x end; exp(y) end)) == plain(:(begin y = begin x end; exp(y) end))
    @test dropped(:(begin a = z; t = x end)) == plain(:(begin x end))
    @test dropped(:(begin y = if c; t = x else u = z end; exp(y) end)) ==
          plain(:(begin y = if c; x else z end; exp(y) end))
    @test dropped(:(begin begin t = x end; exp(x) end)) == plain(:(begin begin end; exp(x) end))
    @test dropped(:(begin if c; t = x end; exp(x) end)) == plain(:(begin if c; end; exp(x) end))
end

end # module
