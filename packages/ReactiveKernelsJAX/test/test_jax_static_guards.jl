import ReactiveKernelsJAX
using ReactiveKernels, Test, Enzyme
using LogExpFunctions: log1pexp

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

@kernel jax_prepared_integer_guard(x::Float64, n::Int) = begin
    value = if isfinite(n) && isinteger(n) && n >= 0 && isfinite(x) && 0 <= x && x <= 1
        x * x
    else
        -Inf
    end
    return value
end

# The short names overlap all three backend namespaces (jnp, jsp, jax).
# They must not change whether an expression is static while JAX traces.
@kernel jax_prepared_integer_math(x::Float64, n::Int, p::Int, j::Int) = begin
    value = if isfinite(n) && isfinite(exp(p)) && isfinite(log1pexp(j)) && n >= 0
        x > 0 || throw(ArgumentError("x must be positive in the selected arm"))
        log(x)
    else
        -Inf
    end
    return value
end

@kernel jax_prepared_integer_rows(x::Float64, n::Int, rows::Vector{Vector{Float64}}) = begin
    terms = plate(rows) do row
        if isfinite(n) && isinteger(n) && n >= 0
            x * x * sum(row)
        else
            0.0
        end
    end
    total = sum(terms)
    return total
end

@kernel jax_dynamic_integer_guard(first::Int, n::Int) = begin
    result = begin
        if first < 0
            throw(ArgumentError("first must be nonnegative"))
        end
        fill(Float64(first), n)
    end
end

@kernel jax_dynamic_integer_branch(x::Float64, first::Int, selected::Bool, n::Int) = begin
    values = if selected
        first >= 0 || throw(ArgumentError("selected first must be nonnegative"))
        fill(x * x * (first + 1), n)
    else
        fill(x, n)
    end
    total = sum(values)
end

@kernel jax_dynamic_integer_rows(x::Float64, first::Int, selected::Bool,
                                 rows::Vector{Vector{Float64}}) = begin
    terms = plate(rows) do row
        if selected
            first >= 0 || throw(ArgumentError("row first must be nonnegative"))
            x * x * (first + 1) * sum(row)
        else
            x * sum(row)
        end
    end
    total = sum(terms)
end

@testset "jax_source: positional integers and Bool stay dynamic beside prepared data" begin
    source = jax_source(jax_dynamic_integer_guard; have = (:first, :n), want = :result,
        types = (first = Int, n = Int), data = (:n,))
    native = prepare(jax_dynamic_integer_guard; have = (:first, :n), want = :result)
    @test native(2, 3) == fill(2.0, 3)
    @test_throws ArgumentError native(-1, 3)
    @test !occursin(r"(?m)^\s*if first < 0:", string(source))
    @test occursin("_rk_check(", string(source))
    @test all(n -> string(source) == string(jax_source(jax_dynamic_integer_guard;
        have = (:first, :n), want = :result, types = (first = Int, n = Int), data = (; n))),
        (0, 1, 19, 73))

    # Multiple entries use the shared function emitter. A positional Bool
    # (also an Integer in Julia) must remain dynamic there too.
    branches = jax_source(jax_dynamic_integer_branch; data = (:n,),
        functions = (values = :values, total = :total))
    branch_native = prepare(jax_dynamic_integer_branch;
        have = (:x, :first, :selected, :n), want = :total)
    cases = [(0.4, first, selected, n) for n in (0, 1, 19, 73)
             for (first, selected) in ((0, true), (2, true), (-1, false))]
    expected = [branch_native(args...) for args in cases]
    gradients = [Enzyme.autodiff(Enzyme.Reverse, branch_native, Enzyme.Active,
        Enzyme.Active(x), Enzyme.Const(first), Enzyme.Const(selected), Enzyme.Const(n))[1][1]
        for (x, first, selected, n) in cases]
    @test_throws ArgumentError branch_native(0.4, -1, true, 3)

    bindings = (Vector{Float64}[], [Float64[]], [Float64[], [0.2, 0.3], [0.7]],
                [fill(0.5, k) for k in 1:19])
    rows_sources = [jax_source(jax_dynamic_integer_rows; data = (; rows), want = :total)
                    for rows in bindings]
    @test all(s -> string(s) == string(first(rows_sources)), rows_sources)
    @test occursin("jax.vmap(", string(first(rows_sources)))
    rows_native = prepare(jax_dynamic_integer_rows;
        have = (:x, :first, :selected, :rows), want = :total)
    rows_expected = [rows_native(0.4, first, selected, rows) for rows in bindings
                     for (first, selected) in ((2, true), (-1, false))]
    rows_gradients = [Enzyme.autodiff(Enzyme.Reverse, rows_native, Enzyme.Active,
        Enzyme.Active(0.4), Enzyme.Const(first), Enzyme.Const(selected), Enzyme.Const(rows))[1][1]
        for rows in bindings for (first, selected) in ((2, true), (-1, false))]

    if !rk_jax_available()
        @test_skip false
    else
        mktempdir() do dir
            write(joinpath(dir, "guard.py"), source)
            write(joinpath(dir, "branches.py"), branches)
            write(joinpath(dir, "rows.py"), first(rows_sources))
            driver = joinpath(dir, "check.py")
            write(driver, "CASES = [" * join(_rk_py_input.(cases), ", ") * "]\nEXPECTED = " * _rk_py(expected) *
                "\nGRADIENTS = " * _rk_py(gradients) * "\nROWS = " * _rk_py(collect(bindings)) *
                "\nROWS_EXPECTED = " * _rk_py(rows_expected) *
                "\nROWS_GRADIENTS = " * _rk_py(rows_gradients) * "\n" * raw"""
import jax
import numpy as np
import guard, branches, rows

def raises(fn, message):
    try:
        jax.block_until_ready(fn())
    except Exception as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError('missing authored error: ' + message)

traces = []
def call(first, data):
    traces.append(1)
    return guard.kernel(first, **data)
compiled = jax.jit(call)
data = guard.prepare_data(n=3)
for first in (2, 0, 7):
    np.testing.assert_array_equal(compiled(np.int64(first), data), np.full(3, first))
assert len(traces) == 1, traces
raises(lambda: compiled(np.int64(-1), data), 'first must be nonnegative')
assert len(traces) == 1, traces
for n in (0, 1, 19, 73):
    np.testing.assert_array_equal(compiled(np.int64(2), guard.prepare_data(n=n)), np.full(n, 2))

branch_total = jax.jit(jax.value_and_grad(
    lambda x, first, selected, data: branches.total(x, first, selected, **data)))
branch_values = jax.jit(
    lambda x, first, selected, data: branches.values(x, first, selected, **data))
for (x, first, selected, n), value, gradient in zip(CASES, EXPECTED, GRADIENTS):
    data = branches.prepare_data(n=n)
    args = (x, np.int64(first), np.bool_(selected))
    actual, derivative = branch_total(*args, data)
    np.testing.assert_allclose(actual, value, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(derivative, gradient, rtol=1e-12, atol=1e-12)
    values = branch_values(*args, data)
    np.testing.assert_allclose(values, np.full(n, x*x*(first+1) if selected else x))
raises(lambda: jax.jit(branches.total)(0.4, np.int64(-1), np.bool_(True),
                                     **branches.prepare_data(n=3)), 'selected first must be nonnegative')

rows_total = jax.jit(jax.value_and_grad(
    lambda x, first, selected, data: rows.kernel(x, first, selected, **data)))
index = 0
for raw in ROWS:
    raw = [np.asarray(row, dtype=float) for row in raw]
    before = [row.copy() for row in raw]
    data = rows.prepare_data(rows=raw)
    for first, selected in ((2, True), (-1, False)):
        value, gradient = rows_total(0.4, np.int64(first), np.bool_(selected), data)
        np.testing.assert_allclose(value, ROWS_EXPECTED[index], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(gradient, ROWS_GRADIENTS[index], rtol=1e-12, atol=1e-12)
        index += 1
    for a, b in zip(raw, before):
        np.testing.assert_array_equal(a, b)
raises(lambda: jax.jit(rows.kernel)(0.4, np.int64(-1), np.bool_(True),
    **rows.prepare_data(rows=[np.ones(2)])), 'row first must be nonnegative')

def regions(value):
    if isinstance(value, dict):
        return sum(regions(x) for x in value.values())
    if isinstance(value, (tuple, list)):
        return sum(map(regions, value))
    value = getattr(value, 'jaxpr', value)
    if hasattr(value, 'eqns'):
        return len(value.eqns) + sum(regions(eq.params) for eq in value.eqns)
    return 0

for fn in (rows.kernel, jax.grad(rows.kernel)):
    counts = []
    for n in (0, 1, 19, 73):
        data = rows.prepare_data(rows=[np.ones(k) for k in range(n)])
        counts.append(regions(jax.make_jaxpr(fn)(0.4, np.int64(2), np.bool_(True), **data)))
    assert counts[-1] <= counts[-2], counts
    print('dynamic guard trace equation counts:', counts)
print('dynamic positional guards: values, errors, one trace, ordinary AD, empty/ragged inputs passed')
""")
            @test rk_jax_passes(`$driver`)
        end
    end
end

@testset "jax_source: static predicates respect operand boundaries" begin
    RK = ReactiveKernels
    for name in ("n", "p", "j", "np", "sp", "ax", "finite", "count")
        arg = ReactiveKernelsJAX.Operand(name, Int, true)
        result = ReactiveKernelsJAX._jax_typed_result(Bool, [arg], "jnp.isfinite(" * name * ")")
        @test result.static
        @test result.code == "np.isfinite(" * name * ")"
        special = ReactiveKernelsJAX._jax_typed_result(Float64, [arg], "jsp.gammaln(" * name * ")")
        @test special.static
        @test special.code == "ssp.gammaln(" * name * ")"
        staged = ReactiveKernelsJAX._jax_typed_result(Int, [arg], "jax.lax.stop_gradient(" * name * ")")
        @test !staged.static
    end
    # A shape expression is static even if the array it describes is staged.
    # Mask the whole operand before a shorter argument within it, and never
    # treat text inside a Python string as a backend operation.
    n = ReactiveKernelsJAX.Operand("n", Int, true)
    shape = ReactiveKernelsJAX.Operand("jnp.asarray(n).shape[0]", Int, true)
    @test !ReactiveKernelsJAX._jax_stages("n + jnp.asarray(n).shape[0]", [n, shape])
    @test ReactiveKernelsJAX._jax_stages("jnp.log(jnp.asarray(n).shape[0]) + n", [n, shape])
    @test !ReactiveKernelsJAX._jax_stages("'jnp.isfinite(n)' == label", [n])
    @test !ReactiveKernelsJAX._jax_stages("jnp.pi + n", [n])
end

@testset "jax_source: prepared integer guards preserve values and ordinary AD" begin
    source = jax_source(jax_prepared_integer_guard; types = (x = Float64, n = Int),
        data = (n = 5,), functions = (value = :value,))
    @test occursin("np.isfinite(n)", string(source))
    @test !occursin("jnp.isfinite(n)", string(source))
    @test occursin("jax.lax.cond(", string(source))
    @test all(n -> string(source) == string(jax_source(jax_prepared_integer_guard;
        types = (x = Float64, n = Int), data = (; n), functions = (value = :value,))),
        (-1, 0, 1, 73))
    native = prepare(jax_prepared_integer_guard; have = (:x, :n), want = :value)
    math_source = jax_source(jax_prepared_integer_math;
        data = (n = 5, p = 2, j = 3), functions = (value = :value,))
    math_native = prepare(jax_prepared_integer_math; have = (:x, :n, :p, :j), want = :value)

    if !rk_jax_available()
        @test_skip false
    else
        for (x, n) in ((0.4, 5), (0.4, 0), (0.4, -1), (-0.2, 5), (1.2, 5))
            result = rk_jax_evaluate(source, :value, (x, n); grad = :joint, prepare = :arguments)
            @test isequal(result.value, native(x, n)) || result.value ≈ native(x, n)
            @test isequal(result.joint_value, result.value)
            derivative = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                Enzyme.Active(x), Enzyme.Const(n))[1][1]
            @test result.grad ≈ derivative
        end
        # JAX rejects nonfinite inputs with a zero derivative. Ordinary
        # Enzyme currently returns NaN here even without ReactiveKernels;
        # benchmark/repro_enzyme_inactive_nonfinite_guard.jl isolates it.
        for x in (NaN, Inf, -Inf)
            result = rk_jax_evaluate(source, :value, (x, 5);
                grad = :joint, prepare = :arguments)
            @test result.value == native(x, 5) == -Inf
            @test result.joint_value == -Inf
            @test result.grad == 0.0
        end
        for (x, n) in ((0.4, 5), (-0.4, -1))
            result = rk_jax_evaluate(math_source, :value, (x, n, 2, 3);
                grad = :joint, prepare = :arguments)
            @test result.value ≈ math_native(x, n, 2, 3)
            derivative = Enzyme.autodiff(Enzyme.Reverse, math_native, Enzyme.Active,
                Enzyme.Active(x), Enzyme.Const(n), Enzyme.Const(2), Enzyme.Const(3))[1][1]
            @test result.grad ≈ derivative
        end
        @test_throws ArgumentError math_native(-0.4, 5, 2, 3)
        err = try
            rk_jax_evaluate(math_source, :value, (-0.4, 5, 2, 3); prepare = :arguments)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("x must be positive in the selected arm", sprint(showerror, err))
    end
end

@testset "jax_source: static guards in empty, ragged and growing plates" begin
    bindings = (Vector{Float64}[], [Float64[]], [Float64[], [0.2, 0.3], [0.7]],
                [collect(range(0.1; step = 0.02, length = k)) for k in 1:19])
    sources = [jax_source(jax_prepared_integer_rows; data = (n = 5, rows = rows),
        functions = (value = :total,)) for rows in bindings]
    @test all(s -> string(s) == string(first(sources)), sources)
    @test occursin("jax.vmap(", string(first(sources)))
    native = prepare(jax_prepared_integer_rows; have = (:x, :n, :rows), want = :total)
    if !rk_jax_available()
        @test_skip false
    else
        for rows in bindings, n in (-1, 5)
            original = deepcopy(rows)
            result = rk_jax_evaluate(first(sources), :value, (0.4, n, rows);
                grad = :joint, prepare = :arguments)
            @test result.value ≈ native(0.4, n, rows)
            derivative = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                Enzyme.Active(0.4), Enzyme.Const(n), Enzyme.Const(rows))[1][1]
            @test result.grad ≈ derivative
            @test rows == original
        end
        mktempdir() do dir
            write(joinpath(dir, "model.py"), first(sources))
            driver = joinpath(dir, "trace.py")
            write(driver, raw"""
import jax
import numpy as np
import model

def regions(value):
    if isinstance(value, dict):
        return sum(regions(x) for x in value.values())
    if isinstance(value, (tuple, list)):
        return sum(map(regions, value))
    value = getattr(value, 'jaxpr', value)
    if hasattr(value, 'eqns'):
        return len(value.eqns) + sum(regions(eq.params) for eq in value.eqns)
    return 0

for f in (model.value, jax.grad(model.value)):
    counts = []
    for size in (0, 1, 19, 73):
        prepared = model.prepare_data(n=size, rows=[np.ones(k) for k in range(size)])
        counts.append(regions(jax.make_jaxpr(f)(0.4, **prepared)))
    # Empty/singleton traces may simplify; growing the nonempty plate must
    # not replicate its body or reachable branch/call regions.
    assert counts[-1] <= counts[-2], counts
    print('static guard trace equation counts:', counts)
""")
            @test rk_jax_passes(`$driver`)
        end
    end
end
