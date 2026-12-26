# A law's `log(scale)` under the branch that tests its scale emits no domain
# check. A model hands a law its `Float64` scale as `1.0 * s` in the arm of
# `s > 0 ? ... : -Inf` (RKPPL's support test and `Float64` port), so the law's
# `log_scale = log(scale)` reads a product of a value the arm's guard bounds.
# That check could never fail, and on a device each evaluated check copies its
# predicate to the host on every call, so valid data traced one per law (snag
# `jax-cell-verdict-90a4ab91`). An operand the guard does not bound keeps its
# check, and the check still raises.
module JAXGuardedLogScaleTests
using Test, ReactiveKernels, ReactiveKernelsDistributionKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
include("jax_python.jl")

# A scale every cell shares, as `y[i] .~ Normal.(m, s)`.
@kernel shared_scale(s::Float64, m::Vector{Float64}, y::Vector{Float64}) = begin
    terms = plate(y, m, Ref(s)) do x, mu, c
        c > 0 ? normal(1.0 * mu, 1.0 * c).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
# A scale each cell computes and tests, as `Normal.(a, s ./ sqrt.(k))` (here
# without the root, whose own check on unprepared data would stay).
@kernel cell_scale(s::Float64, a::Float64, k::Vector{Float64}, y::Vector{Float64}) = begin
    terms = plate(y, k, Ref(a), Ref(s)) do x, w, mu, c
        scale = c * w
        scale > 0 ? normal(1.0 * mu, 1.0 * scale).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
# A product of the scale computed before the branch, and a sum of two bounded
# scales: what the guards bound is tested where the logarithm runs.
@kernel computed_before(s::Float64, t::Float64, y::Vector{Float64}) = begin
    terms = plate(y, Ref(s), Ref(t)) do x, c, d
        both = 2.0 * c + d
        (c > 0) & (d > 0) ? normal(0.0, both).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
# A product with a value no guard bounds, and a guard that does not bound the
# scale, keep the check.
@kernel unbounded_scale(s::Float64, t::Float64, y::Vector{Float64}) = begin
    terms = plate(y, Ref(s), Ref(t)) do x, c, d
        c > 0 ? normal(0.0, c * d).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
@kernel shifted_scale(s::Float64, y::Vector{Float64}) = begin
    terms = plate(y, Ref(s)) do x, c
        c > -1 ? normal(0.0, 1.0 * c).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
# The bounded copy escapes its arm: outside the branch nothing bounds it.
@kernel escaped_scale(s::Float64, y::Vector{Float64}) = begin
    terms = plate(y, Ref(s)) do x, c
        scale = c > 0 ? 1.0 * c : c - 1.0
        normal(0.0, scale).logpdf(1.0 * x)
    end
    total = sum(terms)
end

log_checks(src) = count("DomainError: log of a negative real value", string(src))

# Counts the host callbacks traced in the value and gradient with respect to
# the first argument; each is a check evaluated on every call.
const CALLBACKS = raw"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("rk_module", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
import jax
import numpy as np
exec(open(sys.argv[2]).read())
def callbacks(x):
    if hasattr(x, "eqns"):
        return sum((e.primitive.name == "debug_callback") + callbacks(e.params) for e in x.eqns)
    if hasattr(x, "jaxpr"):
        return callbacks(x.jaxpr)
    if isinstance(x, dict):
        return sum(map(callbacks, x.values()))
    if isinstance(x, (list, tuple)):
        return sum(map(callbacks, x))
    return 0
vg = jax.value_and_grad(lambda u: module.kernel(u, *ARGS[1:]))
print(callbacks(jax.make_jaxpr(vg)(ARGS[0])))
"""
function traced_callbacks(src, args)
    mktempdir() do dir
        write(joinpath(dir, "module.py"), src)
        write(joinpath(dir, "args.py"), _rk_jax_args(rk_jax_inputs(args)))
        write(joinpath(dir, "callbacks.py"), CALLBACKS)
        parse(Int, readchomp(`$RK_JAX_PYTHON $(joinpath(dir, "callbacks.py")) $(joinpath(dir, "module.py")) $(joinpath(dir, "args.py"))`))
    end
end

const Y = [0.1, -0.2, 0.3, 0.05]
const CASES = (
    (shared_scale, (:s, :m, :y), (0.7, [0.0, 0.2, -0.1, 0.4], Y), 0),
    (cell_scale, (:s, :a, :k, :y), (0.7, 0.1, [1.0, 0.5, 2.0, 0.25], Y), 0),
    (computed_before, (:s, :t, :y), (0.7, 0.4, Y), 0),
    (unbounded_scale, (:s, :t, :y), (0.7, 0.4, Y), 1),
    (shifted_scale, (:s, :y), (0.7, Y), 1),
    (escaped_scale, (:s, :y), (0.7, Y), 1),
)

@testset "a law's log scale under the branch that bounds it emits no check" begin
    for (k, have, args, checks) in CASES
        src = jax_source(k; have, want = :total)
        @test log_checks(src) == checks
        rk_jax_available() || continue
        native = prepare(k; have, want = :total)
        got = rk_jax_evaluate(src, :kernel, args; grad = true)
        @test got.value ≈ native(args...) rtol = 1e-12
        h = 1e-6
        slope = (native(args[1] + h, args[2:end]...) - native(args[1] - h, args[2:end]...)) / 2h
        @test got.grad ≈ slope rtol = 1e-6
        # Valid data trace a host callback only where a check stays.
        @test traced_callbacks(src, args) == checks
    end
    rk_jax_available() || return @test_skip "RK_JAX_PYTHON not set"
    # Where the guard does not bound the scale, a negative scale still raises.
    for (k, args) in ((shifted_scale, (-0.5, Y)), (unbounded_scale, (0.7, -0.4, Y)),
                      (escaped_scale, (-0.5, Y)))
        have = k === unbounded_scale ? (:s, :t, :y) : (:s, :y)
        native = prepare(k; have, want = :total)
        @test_throws DomainError native(args...)
        @test_throws "DomainError: log of a negative real value" rk_jax_evaluate(
            jax_source(k; have, want = :total), :kernel, args)
    end
    # A guarded scale that fails its test takes the other arm.
    for (k, args) in ((shared_scale, (-0.5, [0.0, 0.2, -0.1, 0.4], Y)),
                      (cell_scale, (-0.5, 0.1, [1.0, 0.5, 2.0, 0.25], Y)))
        have = k === shared_scale ? (:s, :m, :y) : (:s, :a, :k, :y)
        native = prepare(k; have, want = :total)
        @test native(args...) == -Inf
        @test rk_jax_evaluate(jax_source(k; have, want = :total), :kernel, args).value == -Inf
    end
end
end
