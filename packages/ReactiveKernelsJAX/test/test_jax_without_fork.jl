module JAXWithoutForkTests
using ReactiveKernels, Test
using ReactiveKernels.Procedures
include("jax_python.jl")

# With `:nan` and `:checkify` a module that has a check refuses a JAX without
# our fork, as it is imported. One whose only checks are those of `first`,
# `last` and the first or last row the kernel computes reaches them only while
# JAX traces an array without entries, so it asks for the fork there
# (`_JAX_WITHOUT_FORK`).
const V = Vector{Float64}
@kernel fork_cube_graph(x::Float64) = begin
    y::Float64 = x * x * x
    dy::Float64 = 3 * x * x
    return y, dy
end
const fork_cube = scalar_derivative_rule(fork_cube_graph; primal = :y, partials = (x = :dy,), name = :fork_cube)
@kernel fork_log_graph(x::Float64) = begin
    y::Float64 = log(x)
    dy::Float64 = inv(x)
    return y, dy
end
const fork_log = scalar_derivative_rule(fork_log_graph; primal = :y, partials = (x = :dy,), name = :fork_log)
@kernel fork_first_graph(x::V, dx::V, bar::Float64) = begin
    y = first(x) * sum(x)
    tangent = first(dx) * sum(x) + first(x) * sum(dx)
    cotangent = bar .* first(x) .* one.(x)
    return y, tangent, cotangent
end
const fork_first = derivative_rule(fork_first_graph; primal = :y, directions = (x = :dx,), tangent = :tangent,
    covector = :bar, cotangents = (x = :cotangent,), name = :fork_first)
@kernel fork_reads(x::V, y::V, k::Int, use::Bool) = begin
    top = first(x) + sum(y)
    bottom = last(x) * sum(y)
    rows = map(v -> v .* y, x)
    toprow = sum(rows[1])
    endrow = sum(rows[end])
    bottomrow = sum(last(rows))
    arm = use ? last(x) + sum(y) : -1.0
    ruled = fork_cube(first(x)) + sum(y)
    largest = first(x) + maximum(y)
    plain = sum(x) + sum(y)
    # Each of these has another check, or reads what nothing checks.
    entry = x[1] + sum(y)
    picked = first(x) + y[k]
    rowk = sum(rows[k])
    row2 = sum(rows[2])
    armrow = use ? sum(rows[1]) : -1.0
    # The mask may select nothing, so these rows may not exist though some are stored.
    some = map(v -> v .* y, x[x .> 0])
    somefirst = sum(some[1])
    someend = sum(some[end])
    somefirstcall = sum(first(some))
    root = sqrt(first(x)) + sum(y)
    checkedrule = fork_log(first(x)) + sum(y)
    readrule = fork_first(x) + sum(y)
end
@kernel fork_below(x::V, y::V) = begin
    below = first(x) < sum(y)
end
const ENDS = (:top, :bottom, :toprow, :endrow, :bottomrow, :arm, :ruled, :largest)
const OTHERS = (:entry, :picked, :rowk, :row2, :armrow, :somefirst, :someend, :somefirstcall, :root, :checkedrule, :readrule)
fork_source(mode, functions; kwargs...) = jax_source(fork_reads; have = (:x, :y, :k, :use), functions,
    runtime_checks = mode, (mode === :nan ? (; rejecting = keys(functions)) : (;))..., kwargs...)
# Where a JAX without the fork is refused.
refused(src) = occursin("\nif not hasattr(checkify.Error, \"has_error\"):\n", src.text) ?
    (occursin("\n    raise ImportError(", src.text) ? :import : :check) : :never
needs_fork(src) = any(startswith("jax @ git+"), jax_requirements(src))

@testset "which modules of :$mode a JAX without the fork imports" for mode in (:nan, :checkify)
    for want in ENDS
        src = fork_source(mode, (; density = want))
        # The caller still learns of the check and of the fork.
        @test (want, refused(src), jax_has_checks(src), needs_fork(src)) == (want, :check, true, true)
    end
    for want in OTHERS
        src = fork_source(mode, (; density = want))
        @test (want, refused(src), jax_has_checks(src), needs_fork(src)) == (want, :import, true, true)
    end
    src = fork_source(mode, (; density = :plain))
    @test (refused(src), jax_has_checks(src), needs_fork(src)) == (:never, false, false)
    # A check of any function counts, wherever it stands.
    for (functions, where_) in (((; density = :top, other = :bottom), :check), ((; density = :top, other = :plain), :check),
                                ((; density = :top, other = :entry), :import), ((; other = :entry, density = :top), :import))
        @test refused(fork_source(mode, functions)) == where_
    end
end
@testset "the other modes and a method are as before" begin
    for mode in (:raise, :debug_check), want in ENDS
        @test refused(fork_source(mode, (; density = want))) == :never
    end
    # A method has checks of its own.
    method = Procedure(:fork_method; inputs = [:p => V, :q => V, :go => Bool], outputs = :r,
        body = [If(:go, [Call(:r, KernelCallee(fork_below), (:p, :q))], [Literal(:r, false)])])
    src = jax_source(method; runtime_checks = :checkify)
    @test occursin("        raise ImportError(", src.text) && !occursin("_rk_unchecked", src.text)
end

# Each module, imported by a JAX whose checkify has no `has_error`, and where
# running checkify is an error: the module must not use it there.
const WITHOUT_FORK = raw"""
import importlib, math, sys
import jax, jax.numpy as jnp, numpy as np
from jax.experimental import checkify
jax.config.update("jax_enable_x64", True)
transform = checkify.checkify
if hasattr(checkify.Error, "has_error"):
    del checkify.Error.has_error


def unused(*args, **kwargs):
    raise AssertionError("checkify ran in a module without the fork")


checkify.checkify = unused
mode, dtype = sys.argv[1], getattr(jnp, sys.argv[2])
close = lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12 if dtype == jnp.float64 else 1e-5)
x, y, none = jnp.array([2.0, 2.5, -7.0], dtype), jnp.array([0.5, 2.0, 1.0], dtype), jnp.zeros(0, dtype)
first, last, one = np.eye(3)[0], np.eye(3)[2], np.ones(3)


@jax.custom_vjp
def cube(v):
    return v ** 3


cube.defvjp(lambda v: (v ** 3, v), lambda v, g: (g * 3 * v ** 2,))
wants = {"top": lambda x: (x[0] + 3.5, first), "bottom": lambda x: (x[2] * 3.5, 3.5 * last), "toprow": lambda x: (x[0] * 3.5, 3.5 * first),
         "endrow": lambda x: (x[2] * 3.5, 3.5 * last), "bottomrow": lambda x: (x[2] * 3.5, 3.5 * last), "arm": lambda x: (x[2] + 3.5, last),
         "ruled": lambda x: (x[0] ** 3 + 3.5, 3 * x[0] ** 2 * first), "largest": lambda x: (x[0] + 2.0, first)}


def refused(f, *args):
    try:
        f(*args)
    except ImportError as e:
        assert "to trace this access" in str(e) and "pip install 'jax @ git+" in str(e), e
        return
    raise AssertionError("an array without entries did not ask for the fork")


for name in sys.argv[3:]:
    module = importlib.import_module(name)
    want = wants[name]
    f = lambda x, y: module.density(x, y, 2, True)
    value, grad = want(np.asarray(x, dtype=float))
    for g in (jax.value_and_grad(f), jax.jit(jax.value_and_grad(f))):
        # One function, called with and without entries in turn.
        for _ in range(2):
            v, d = g(x, y)
            close(v, value), close(d, grad)
            refused(g, none, y)
    v, d = jax.jit(jax.vmap(jax.value_and_grad(f), (0, None)))(jnp.stack([x, 2 * x]), y)
    for i in range(2):
        value_i, grad_i = want((i + 1) * np.asarray(x, dtype=float))
        close(v[i], value_i), close(d[i], grad_i)
    # A JAX release's checkify loses a custom_vjp after a check: 0 instead of 12.
    close(jax.grad(lambda x: 0 * f(x, y) + cube(x[0]))(x), 12 * first)
    close(jax.grad(lambda x: cube(f(x, y)))(x), 3 * value ** 2 * grad)
    error, d = transform(jax.grad(lambda x: 0 * f(x, y) + cube(x[0])))(x)
    error.throw()
    close(d, 12 * first)
    call = lambda x, y, run: jax.lax.cond(run, lambda x: f(x, y), lambda x: jnp.asarray(-1, x.dtype), x)
    close(call(x, y, True), value), close(call(x, y, False), -1)
    # JAX traces both arms, so an arm that is not taken asks too.
    refused(call, none, y, False), refused(jax.jit(call), none, y, True)
    if name == "largest":
        refused(f, x, none), refused(f, none, none)
    if mode == "nan":
        evaluate = module.checked_value_and_grad(module.density)
        fixed = lambda x: evaluate(x, y, 2, True)
        for h in (fixed, jax.jit(fixed)):
            v, d, status = h(x)
            close(v, value), close(d, grad)
            assert int(status) == 0
        v, d, status = jax.jit(jax.vmap(fixed))(jnp.stack([x, 2 * x]))
        close(v, [want((i + 1) * np.asarray(x, dtype=float))[0] for i in range(2)])
        assert np.asarray(status).tolist() == [0, 0]
        assert module.explain(module.density, x, y, 2, True) is None
        refused(fixed, none), refused(module.explain, module.density, none, y, 2, True)
print("without the fork:", *sys.argv[1:])
"""
if !rk_jax_available()
    @test_skip "RK_JAX_PYTHON not set"
else
    @testset "a module of :$mode without the fork, $dtype" for mode in (:nan, :checkify), dtype in (Float64, Float32)
        mktempdir() do dir
            names = dtype === Float64 ? ENDS : (:bottom,)
            for want in names
                write(joinpath(dir, "$want.py"), fork_source(mode, (; density = want); float_type = dtype))
            end
            write(joinpath(dir, "driver.py"), WITHOUT_FORK)
            @test rk_jax_passes(`$(joinpath(dir, "driver.py")) $mode $(lowercase(string(dtype))) $(collect(String.(names)))`)
        end
    end
    @testset "the names of a module of :$mode do not meet the helpers'" for mode in (:nan, :checkify)
        src = fork_source(mode, (; _rk_unchecked = :bottom, density = :top))
        @test refused(src) == :check
        @test rk_jax_evaluate(src, :density, ([2.0, -7.0], [0.5], 1, true)).value == 2.5
        # A module's own names begin with no underscore.
        @test rk_jax_evaluate(src, :rk_unchecked, ([2.0, -7.0], [0.5], 1, true)).value == -3.5
    end
end
end
