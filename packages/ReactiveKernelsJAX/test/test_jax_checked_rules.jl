module JAXCheckedRuleTests
using ReactiveKernels, Test
using ReactiveKernels: FactorizationFailure
include("jax_python.jl")

# Custom derivative rules whose code runs a runtime check, in modules whose
# functions run through `checkify`: checkify adds no checks to a JAX custom
# rule, so the call has to report the rule's failed check.

# A check in the function and in its partials (`log`'s domain check).
@kernel checked_log_graph(x::Float64) = begin
    y::Float64 = log(x)
    dy::Float64 = inv(x)
    return y, dy
end
const checked_log = scalar_derivative_rule(checked_log_graph; primal = :y, partials = (x = :dy,),
                                           name = :checked_log)
# A check only the partial runs.
@kernel checked_slope_graph(x::Float64) = begin
    y::Float64 = x * x
    dy::Float64 = 2 * sqrt(x) * sqrt(x)
    return y, dy
end
const checked_slope = scalar_derivative_rule(checked_slope_graph; primal = :y, partials = (x = :dy,),
                                             name = :checked_slope)
# A check in a function the module has already translated for another caller.
@traceable checked_shared_root(x) = sqrt(x)
@kernel checked_root_graph(x::Float64) = begin
    y::Float64 = checked_shared_root(x)
    dy::Float64 = 0.5 / y
    return y, dy
end
const checked_root = scalar_derivative_rule(checked_root_graph; primal = :y, partials = (x = :dy,),
                                            name = :checked_root)
# A rule without any check.
@kernel plain_cube_graph(x::Float64) = begin
    y::Float64 = x * x * x
    dy::Float64 = 3 * x * x
    return y, dy
end
const plain_cube = scalar_derivative_rule(plain_cube_graph; primal = :y, partials = (x = :dy,),
                                          name = :plain_cube)
# An array derivative rule with an authored check.
@traceable function checked_norm_joint(x)
    total = sum(x)
    total > 0 || throw(ArgumentError("the {total} must be positive"))
    log(total), inv(total) .* one.(x)
end
@kernel checked_norm_graph(x::Vector{Float64}, dx::Vector{Float64}, bar::Float64) = begin
    (y, partial) = checked_norm_joint(x)
    tangent = sum(partial .* dx)
    cotangent = partial .* bar
    return y, tangent, cotangent
end
const checked_norm = derivative_rule(checked_norm_graph; primal = :y, directions = (x = :dx,),
    tangent = :tangent, covector = :bar, cotangents = (x = :cotangent,), name = :checked_norm)

# A numerical failure in the rule's function, and one only its partial runs.
@traceable function checked_pivot(p)
    p > 0 || throw(FactorizationFailure("the pivot is not positive"))
    p
end
@kernel checked_pivot_graph(x::Float64) = begin
    y::Float64 = log(checked_pivot(x))
    dy::Float64 = inv(x)
    return y, dy
end
const checked_pivot_log = scalar_derivative_rule(checked_pivot_graph; primal = :y, partials = (x = :dy,),
                                                 name = :checked_pivot_log)
@kernel checked_pivot_slope_graph(x::Float64) = begin
    y::Float64 = x * x
    dy::Float64 = 2 * checked_pivot(x)
    return y, dy
end
const checked_pivot_slope = scalar_derivative_rule(checked_pivot_slope_graph; primal = :y,
    partials = (x = :dy,), name = :checked_pivot_slope)

@kernel checked_rules(a::Float64, xs::Vector{Float64}) = begin
    call = 2 * checked_log(a) + plain_cube(a)
    # Its own operand in a guarded cell: the check holds for the cells that
    # take it.
    cells = plate(xs, Ref(a)) do x, t
        x > 0 ? checked_log(x * t) : 0.0
    end
    masked = sum(cells)
    # An operand every cell shares, evaluated once (`_jax_guarded_scalar`).
    shared_cells = plate(xs, Ref(a)) do x, t
        x > 0 ? checked_log(t) * x : 0.0
    end
    shared = sum(shared_cells)
    slope = checked_slope(a)
    # The function checks nothing, its derivative each cell.
    slope_cells = plate(xs, Ref(a)) do x, t
        checked_slope(x * x * t)
    end
    slopes = sum(slope_cells)
    earlier = checked_shared_root(a) + checked_root(a)
    array = checked_norm(a .* xs)
end
# A rule whose function checks in the arms of a branch, as the log of a normal probability does.
@traceable checked_sides(x) = x < 1 ? log(x) : log1p(x - 1)
@kernel checked_sides_graph(x::Float64) = begin
    y::Float64 = checked_sides(x)
    dy::Float64 = inv(x)
    return y, dy
end
const checked_log_sides = scalar_derivative_rule(checked_sides_graph; primal = :y, partials = (x = :dy,),
                                                 name = :checked_log_sides)
@kernel checked_branches(a::Float64, xs::Vector{Float64}) = begin
    root = checked_shared_root(a)
    alone = checked_log_sides(a)
    # The parameter decides whether the rule is called.
    decided = a < 2 ? checked_log_sides(a) : 0.0
    cells = plate(xs, Ref(a)) do x, t
        t < 2 ? checked_log_sides(x * x * t) : 0.0
    end
    decided_cells = sum(cells)
    chosen = plate(xs, Ref(a)) do x, t
        x > 0 ? checked_log_sides(x * t) : 0.0
    end
    masked = sum(chosen)
    # Both parts fail for a negative `a`: the one that runs first is reported.
    log_first = masked + checked_shared_root(a)
    root_first = root + decided_cells
    # The same for a rule of an array.
    array = a < 2 ? checked_norm(a .* xs) : 0.0
    array_cells = plate(xs, Ref(a), Ref(xs)) do x, t, v
        checked_norm(x * x * t .* v)
    end
    arrays = sum(array_cells)
    array_first = arrays + checked_shared_root(a)
    root_before_array = root + array
end
const BRANCH_WANTS = (:alone, :decided, :decided_cells, :masked, :log_first, :root_first,
                      :array, :arrays, :array_first, :root_before_array)
branch_source() = jax_source(checked_branches; have = (:a, :xs),
                             functions = NamedTuple{BRANCH_WANTS}(BRANCH_WANTS))
# The default `runtime_checks = :raise` runs a module with a numerical failure
# through checkify too.
@kernel checked_rejections(a::Float64) = begin
    ordinary = checked_log(a) + log(checked_pivot(2.0 - a))
    primal = checked_pivot_log(a)
    partial = checked_pivot_slope(a)
end
const CHECKED_WANTS = (:call, :masked, :shared, :slope, :slopes, :earlier, :array)
checked_source(; kwargs...) = jax_source(checked_rules; have = (:a, :xs),
    functions = NamedTuple{CHECKED_WANTS}(CHECKED_WANTS), rejecting = CHECKED_WANTS, kwargs...)

@testset "a custom derivative rule's runtime checks in a checkified module" begin
    xs = [1.0, -0.5, 2.0]
    total = sum(xs)
    native = NamedTuple{CHECKED_WANTS}(map(
        want -> prepare(checked_rules; have = (:a, :xs), want), CHECKED_WANTS))
    gradient = (call = a -> 2 / a + 3a^2, masked = a -> 2 / a, shared = a -> 3 / a, slope = a -> 2a,
                slopes = a -> 2a * sum(abs2, xs .* xs),
                earlier = a -> 1 / sqrt(a), array = a -> 1 / a)
    for want in CHECKED_WANTS
        @test isfinite(native[want](1.5, xs))
        # Only the derivatives of `slope` and `slopes` are checked.
        want in (:slope, :slopes) ? (@test native[want](-1.5, xs) == native[want](1.5, xs)) :
            @test_throws Union{DomainError,ArgumentError} native[want](-1.5, xs)
    end

    # The default keeps JAX's own rules and the raising checks.
    raising = checked_source()
    @test occursin("@jax.custom_jvp", raising.text) && occursin("rule = _RKDerivativeRule(", raising.text)
    @test !occursin("_RKCheckedJVP", raising.text) && !occursin("checkify", raising.text)
    source = checked_source(runtime_checks = :nan)
    @test occursin("@_RKCheckedJVP\ndef _checked_", source.text)
    @test !occursin("@jax.custom_jvp\ndef _checked_", source.text)
    @test occursin("return _rk_checked_derivative_rule(", source.text)
    # A rule without a check keeps JAX's decorator, beside one with a check.
    @test occursin("@jax.custom_jvp\ndef _plain_cube(", source.text)

    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            write(joinpath(dir, "in_band.py"), source)
            program = """
                import importlib.util
                import jax, jax.numpy as jnp, numpy as np
                spec = importlib.util.spec_from_file_location('in_band', $(_rk_py(joinpath(dir, "in_band.py"))))
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                xs, chains = jnp.array($(_rk_py(xs))), jnp.array([1.5, -1.5, 0.25])

                def check(name, values, gradients):
                    f = lambda a: getattr(m, name)(a, xs)
                    program = jax.jit(jax.vmap(jax.value_and_grad(f)))
                    assert 'callback' not in program.lower(chains).as_text(), name
                    v, g = map(np.asarray, program(chains))
                    np.testing.assert_allclose(v[[0, 2]], values, rtol=1e-12, err_msg=name)
                    np.testing.assert_allclose(g[[0, 2]], gradients, rtol=1e-12, err_msg=name)
                    # The failing chain alone answers NaN, also where it is
                    # differentiated, and in forward mode.
                    assert np.isnan(v[1]), (name, v)
                    value, tangent = jax.jit(lambda a: jax.jvp(f, (a,), (1.0,)))(1.5)
                    np.testing.assert_allclose((value, tangent), (values[0], gradients[0]), rtol=1e-12)
                    assert np.isnan(jax.jit(lambda a: jax.jvp(f, (a,), (1.0,)))(-1.5)[0])
                    alone = np.asarray(jax.jit(jax.vmap(f))(chains))
                    np.testing.assert_allclose(alone[[0, 2]], values, rtol=1e-12, err_msg=name)
                    # A check only the derivative runs leaves the value.
                    assert (alone[1] == alone[0] if name in ('slope', 'slopes')
                            else np.isnan(alone[1])), (name, alone)

                def explained(f, message):
                    try:
                        m.explain(f, -1.5)
                    except Exception as e:
                        assert message in str(e), str(e)
                    else:
                        raise AssertionError('explain did not raise: ' + message)

                """ * join(("check($(_rk_py(string(want))), " *
                    "$(_rk_py([native[want](a, xs) for a in (1.5, 0.25)])), " *
                    "$(_rk_py([gradient[want](a) for a in (1.5, 0.25)])))\n" for want in CHECKED_WANTS)) * """
                for name, message in (('call', 'log of a negative'), ('masked', 'log of a negative'),
                                      ('shared', 'log of a negative'), ('earlier', 'sqrt of a negative'),
                                      ('array', 'the {total} must be positive')):
                    f = lambda a: getattr(m, name)(a, xs)
                    explained(f, message)
                    explained(jax.value_and_grad(f), message)
                slope = lambda a: m.slope(a, xs)
                assert m.explain(slope, -1.5) is None
                explained(jax.value_and_grad(slope), 'a runtime check in the derivative of _checked_slope')
                assert m.explain(jax.value_and_grad(slope), 1.5) is None
                # The rules stay differentiable.
                np.testing.assert_allclose(jax.grad(jax.grad(lambda a: m.call(a, xs)))(1.5),
                                           -2 / 1.5**2 + 6 * 1.5, rtol=1e-12)
                # Masked cells check nothing: no cell of these is taken.
                for name in ('masked', 'shared'):
                    v, g = jax.value_and_grad(lambda a: getattr(m, name)(a, -jnp.abs(xs)))(-1.5)
                    assert v == 0 and g == 0, (name, v, g)
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end

# These checks need the incoming cotangent. Replaying only the primal
# cannot reveal them, and changing the sign of the cotangent matters.
@traceable function checked_pullback(x, bar)
    x[1] * bar != -2 || throw(FactorizationFailure("reverse numerical failure"))
    x[1] * bar >= 0 || throw(ArgumentError("reverse {check} failed"))
    bar .* one.(x)
end
@kernel sum_graph(x::Vector{Float64}, bar::Float64) = begin
    y = sum(x)
    dx = checked_pullback(x, bar)
    return y, dx
end
const checked_sum = derivative_rule(sum_graph; primal = :y, covector = :bar,
    cotangents = (x = :dx,), name = :checked_sum)
@traceable function checked_total(x)
    a = x[1]
    a > -5 || throw(ArgumentError("early check"))
    a > -4 || throw(FactorizationFailure("numerical rejection"))
    a > -3 || throw(ArgumentError("late check"))
    y = checked_sum(x)
    z = abs(a)
    a == 2 ? -Inf : (a == 3 ? -y : y) + sin(z) * sqrt(z)
end
@kernel checked_density(x::Vector{Float64}) = begin
    lp = checked_total(x)
end

@testset "a derivative rule that checks in a branch, under jit" begin
    xs = [1.0, -0.5, 2.0]
    slope = (alone = a -> 1 / a, decided = a -> 1 / a, decided_cells = a -> 3 / a, masked = a -> 2 / a,
             log_first = a -> 2 / a + 0.5 / sqrt(a), root_first = a -> 0.5 / sqrt(a) + 3 / a,
             array = a -> 1 / a, arrays = a -> 3 / a, array_first = a -> 3 / a + 0.5 / sqrt(a),
             root_before_array = a -> 0.5 / sqrt(a) + 1 / a)
    native = NamedTuple{BRANCH_WANTS}(map(
        want -> prepare(checked_branches; have = (:a, :xs), want), BRANCH_WANTS))
    # Julia's own error for a negative `a` names the function that fails first.
    message(want) = try native[want](-1.5, xs); "" catch e; sprint(showerror, e) end
    parts = ("sqrt" => "sqrt of a negative", "log" => "log of a negative", "must be" => "must be positive")
    first_failure = map(BRANCH_WANTS) do want
        text = message(want)
        only(last(p) for p in parts if occursin(first(p), text))
    end
    @test first_failure == map(BRANCH_WANTS) do want
        want in (:root_first, :root_before_array) ? "sqrt of a negative" :
            occursin("array", string(want)) ? "must be positive" : "log of a negative"
    end
    source = branch_source()
    # A rule that checks takes the flag of the earlier checks as an argument.
    @test occursin("@_RKOrderedJVP\ndef _checked_log_sides", source.text)
    @test occursin("return _rk_ordered_derivative_rule(_checked_norm", source.text)
    # One that does not keeps JAX's decorator.
    @test occursin("@jax.custom_jvp\ndef _plain_cube(", checked_source().text)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            write(joinpath(dir, "branches.py"), source)
            program = """
                import importlib.util
                import jax, jax.numpy as jnp, numpy as np
                spec = importlib.util.spec_from_file_location('branches', $(_rk_py(joinpath(dir, "branches.py"))))
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                xs = jnp.array($(_rk_py(xs)))

                def check(name, value, slope, message):
                    f = lambda a: getattr(m, name)(a, xs)
                    both = jax.value_and_grad(f)
                    for run in (both, jax.jit(both), jax.jit(lambda a: jax.jvp(f, (a,), (1.0,)))):
                        np.testing.assert_allclose(run(1.5), (value, slope), rtol=1e-12, err_msg=name)
                    v, g = jax.jit(jax.vmap(both))(jnp.array([1.5, 1.5]))
                    np.testing.assert_allclose((v[1], g[1]), (value, slope), rtol=1e-12, err_msg=name)
                    for run in (jax.jit(f), jax.jit(both), jax.jit(jax.vmap(both))):
                        try:
                            jax.block_until_ready(run(jnp.array([-1.5, -1.5]) if run.__wrapped__ not in (f, both) else -1.5))
                            jax.effects_barrier()
                        except Exception as e:
                            assert message in str(e), (name, str(e))
                        else:
                            raise AssertionError(name + ' did not raise')

                """ * join("check($(_rk_py(string(want))), $(_rk_py(native[want](1.5, xs))), " *
                           "$(_rk_py(slope[want](1.5))), $(_rk_py(first_failure[i])))\n"
                           for (i, want) in enumerate(BRANCH_WANTS))
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end

@testset "keep the first checked failure when discarding a proposal" begin
    native = prepare(checked_density; want = :lp)
    @test_throws ArgumentError native([-5.0])
    @test_throws FactorizationFailure native([-4.0])
    @test_throws ArgumentError native([-3.0])
    src = jax_source(checked_density; functions = (density = :lp,),
                     rejecting = (:density,), runtime_checks = :nan)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            path = joinpath(dir, "model.py")
            write(path, src)
            program = """
                import importlib.util
                import jax, jax.numpy as jnp, numpy as np
                spec = importlib.util.spec_from_file_location('model', $(_rk_py(path)))
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                xs = jnp.array([[0.], [-1.], [-2.], [-3.], [-4.], [-5.], [2.], [1.], [3.]])
                ordinary = jax.vmap(jax.value_and_grad(m.density))
                v, g = jax.jit(ordinary)(xs)
                checked = jax.vmap(m.checked_value_and_grad(m.density))
                batch = jax.jit(checked)
                assert 'callback' not in batch.lower(xs).as_text()
                assert not jax.make_jaxpr(checked)(xs).effects
                assert not jax.make_jaxpr(ordinary)(xs).effects
                value, grad, status = batch(xs)
                np.testing.assert_allclose(value, v)
                np.testing.assert_allclose(grad, g)
                np.testing.assert_allclose(value[:3], $(_rk_py([native([a]) for a in (0., -1., -2.)])))
                # The slope of sin(z) * sqrt(z) at 0 is 0, as in native Julia, and that of the sum 1.
                assert grad[0, 0] == 1
                assert np.isnan(grad[1:3]).all()
                assert np.isnan(value[3]) and np.isneginf(value[4]) and np.isnan(value[5])
                assert np.isneginf(value[6]) and np.isnan(grad[8, 0])
                np.testing.assert_allclose((value[7], grad[7, 0]),
                    ($(_rk_py(native([1.0]))), 1 + np.cos(1) + np.sin(1)/2))
                assert status.dtype == jnp.int32
                np.testing.assert_array_equal(jnp.sign(status), [0, 1, -1, 1, -1, 1, 0, 0, 1])
                assert m.raise_failed(status[0]) is None and m.raise_failed(status[2]) is None

                @jax.jit
                def scan(proposals):
                    def step(first, x):
                        _, _, code = checked(x)
                        return jnp.where((first == 0) & (code > 0), code, first), None
                    return jax.lax.scan(step, jnp.zeros(proposals.shape[1], jnp.int32), proposals)[0]

                # Each step discards every proposal. Keep one code per chain.
                proposals = xs[jnp.array([[0, 4, 6], [1, 3, 7], [5, 1, 2]])]
                for n in (1, 32):
                    first = scan(jnp.tile(proposals, (n, 1, 1)))
                    np.testing.assert_array_equal(first, [status[1], status[3], 0])
                for code, expected in ((first[0], 'reverse {check} failed'), (first[1], 'late check'),
                                       (status[5], 'early check'), (status[8], 'reverse {check} failed')):
                    try:
                        m.raise_failed(code)
                    except RuntimeError as e:
                        assert expected in str(e), e
                    else:
                        raise AssertionError('missing failure: ' + expected)
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end

@testset "numerical failures in a custom derivative rule" begin
    wants = (:ordinary, :primal, :partial)
    source(; kwargs...) = jax_source(checked_rejections; have = (:a,),
        functions = NamedTuple{wants}(wants), rejecting = wants, kwargs...)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        mktempdir() do dir
            for policy in (:raise, :nan)
                write(joinpath(dir, "$policy.py"), source(runtime_checks = policy))
            end
            program = """
                import importlib.util
                import jax, jax.numpy as jnp, numpy as np
                for policy in ('raise', 'nan'):
                    spec = importlib.util.spec_from_file_location(policy, $(_rk_py(dir)) + '/' + policy + '.py')
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)
                    vg = {name: jax.jit(jax.vmap(jax.value_and_grad(getattr(m, name))))
                          for name in ('ordinary', 'primal', 'partial')}
                    v, g = vg['ordinary'](jnp.array([1.5, 3.0]))
                    np.testing.assert_allclose((v[0], g[0]), (np.log(0.75), 1 / 1.5 - 2), rtol=1e-12)
                    assert v[1] == -np.inf, (policy, v)
                    v, g = vg['primal'](jnp.array([1.5, -1.5]))
                    np.testing.assert_allclose((v[0], g[0]), (np.log(1.5), 1 / 1.5), rtol=1e-12)
                    assert v[1] == -np.inf, (policy, v)
                    # Only the derivative fails: -inf where it is taken.
                    v, g = vg['partial'](jnp.array([1.5, -1.5]))
                    np.testing.assert_allclose((v[0], g[0]), (2.25, 3.0), rtol=1e-12)
                    assert v[1] == -np.inf, (policy, v)
                    assert m.partial(-1.5) == 2.25, policy
                    jax.effects_barrier()
                    # An ordinary check still follows the module's policy.
                    if policy == 'nan':
                        assert np.isnan(vg['ordinary'](jnp.array([-1.5]))[0][0])
                        continue
                    try:
                        jax.block_until_ready(vg['ordinary'](jnp.array([-1.5])))
                        jax.effects_barrier()
                    except Exception as e:
                        assert 'log of a negative' in str(e), str(e)
                    else:
                        raise AssertionError('an ordinary check did not raise')
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end
end
