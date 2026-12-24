module JAXLoopCheckTests
using ReactiveKernels, Test
include("jax_python.jl")

# A loop carries the number of the first runtime check that failed and reports
# it once, after its last step. The error is the one Julia throws, the first in
# the order of the steps. A check inside a branch, or after a `break`, is in a
# nested function of the module, and such a loop checks at each step.
@traceable function picked_sum(x, w)
    total = 0.0
    for i in eachindex(x)
        k = floor(Int, x[i])
        total += w[k] * x[i]
    end
    total
end
@traceable function picked_until(x, w)
    total = 0.0
    for i in eachindex(x)
        x[i] < 0 && break
        total += w[floor(Int, x[i])] * x[i]
    end
    total
end
@traceable function picked_nest(x, w)
    total = 0.0
    for i in eachindex(x)
        for j in 1:2
            total += w[floor(Int, x[i]) + j - 1] * x[i]
        end
    end
    total
end
# The loop assigns no outer number but an array, and its check is under a condition.
@traceable function picked_store(x, w)
    y = zeros(length(x))
    for i in eachindex(x)
        if x[i] > 0.5
            y[i] = w[floor(Int, x[i])] * x[i]
        end
    end
    sum(y)
end
# One check is a statement of the loop, the other one inside a branch. Both stay
# at their steps, or the branch's later failure would come first.
@traceable function picked_mixed(x, w)
    total = 0.0
    for i in eachindex(x)
        k = floor(Int, x[i])
        if x[i] > 0.5
            total += w[k] * x[i]
        end
    end
    total
end
# Whether `steps[i]` can fail is decided by the length of `x`, while JAX traces:
# the loop's report of it stays under that condition.
@traceable function picked_shape(x, w)
    steps = (10.0, 20.0, 40.0)
    total = 0.0
    for i in 1:length(x)
        total += steps[i] * w[floor(Int, x[i])]
    end
    total
end
# The length is that of a value of the outer loop, unknown after that loop.
@traceable function picked_row(x, w)
    steps = (10.0, 20.0, 40.0)
    total = 0.0
    for i in 1:2
        row = x[1:length(x)] .* i
        for j in 1:length(row)
            total += steps[j] * row[j]
        end
    end
    total + w[floor(Int, x[1])]
end
@kernel picked(x::Vector{Float64}, w::Vector{Float64}) = begin
    plain = picked_sum(x, w)
    until = picked_until(x, w)
    nest = picked_nest(x, w)
    store = picked_store(x, w)
    mixed = picked_mixed(x, w)
    shape = picked_shape(x, w)
    row = picked_row(x, w)
    return plain
end
# Rows of different lengths: the loop takes lazy steps to the padded width.
@kernel picked_rows(rows::Vector{Vector{Float64}}, w::Vector{Float64}) = begin
    cells = plate(rows) do r
        total = begin
            acc = 0.0
            for t in 1:length(r)
                acc += w[floor(Int, r[t])] * r[t]
            end
            acc
        end
        total
    end
    result = sum(cells)
    return result
end

const names = (:plain, :until, :nest, :store, :mixed, :shape, :row)
const weights = [1.0, 2.0, 4.0]
const inputs = ([1.5, 2.5], [1.5, NaN], [9.5, NaN], [NaN, 9.5], [1.5, 0.25], [-1.0, NaN], [2.5, -1.0, Inf],
                fill(1.5, 4), [1.5, NaN, 1.5, 1.5])
outcome(f, args...) = try f(args...) catch e; string(nameof(typeof(e))) end

@testset "a loop reports its first failed check once" begin
    source = jax_source(picked; have = (:x, :w), functions = NamedTuple{names}(names))
    rows_source = jax_source(picked_rows; want = :result)
    # The function `name` of a module, and how far each check in it is indented.
    body(text, name) = match(Regex("^def $name\\(.*?(?=^def |\\z)", "ms"), text).match
    depths(text) = [length(m[1]) for m in eachmatch(r"^( *)(?:if .*: )?_rk_check\("m, text)]
    for name in (:picked_sum, :picked_nest)
        text = body(string(source), name)
        @test occursin("failed = jnp.where((failed == 0) & ", text)
        @test !isempty(depths(text)) && all(==(4), depths(text))
    end
    for name in (:picked_until, :picked_store, :picked_mixed)
        text = body(string(source), name)
        @test !occursin("failed", text) && all(>(4), depths(text))
    end
    text = body(string(source), :picked_shape)
    # The reports of one loop are gathered into one (`test_jax_gathered_checks.jl`).
    @test occursin(r"^    holds\w* = \(\w+\[-1\] != \d\) if not \(\(x\.size\) <= 3\) else None$"m, text)
    @test occursin(r"^    holds\w* = \w+\[-1\] != \d$"m, text)
    @test occursin(r"^    _rk_check\(\(holds.*\"InexactError.*\"BoundsError"m, text)
    @test occursin(r"^    holds\w* = \w+\[-1\] != \d$"m, body(string(source), :picked_row))
    @test occursin("failed = jnp.where((failed == 0) & ", string(rows_source))

    expected = [(name, x, outcome(prepare(picked; have = (:x, :w), want = name), x, weights))
                for name in names, x in inputs]
    # Julia's own errors differ with the order of the steps.
    @test outcome(picked_sum, [9.5, NaN], weights) == "BoundsError"
    @test outcome(picked_sum, [NaN, 9.5], weights) == "InexactError"
    if rk_jax_available()
        native = prepare(picked_rows; want = :result)
        for rows in ([[1.5], [2.5, 3.5]], [[1.5], [2.5, NaN]], [[9.5, NaN], [1.5]])
            got = try
                rk_jax_evaluate(rows_source, :kernel, (rows, weights); jit = false).value
            catch e
                m = match(r"\w+Error(?=: (?:inexact|index))", sprint(showerror, e))
                m === nothing ? rethrow() : m.match
            end
            @test got == outcome(native, rows, weights)
        end
        mktempdir() do dir
            write(joinpath(dir, "picked.py"), source)
            case(name, x, v) = "(" * join((repr(string(name)), _rk_py(x), _rk_py(v)), ", ") * ")"
            write(joinpath(dir, "cases.py"),
                "CASES = [" * join((case(c...) for c in expected), ",\n") * "]\n")
            driver = joinpath(dir, "driver.py")
            write(driver, raw"""
import jax
import jax.numpy as jnp
import numpy as np
import picked
from cases import CASES

w = jnp.array([1.0, 2.0, 4.0])

def outcome(f, *args):
    try:
        value = jax.block_until_ready(f(*args))
        jax.effects_barrier()
        return float(value)
    except Exception as e:
        kinds = [k for k in ("InexactError", "BoundsError") if k in str(e)]
        assert len(kinds) == 1, str(e)
        return kinds[0]

for name, x, expected in CASES:
    f = getattr(picked, name)
    x = jnp.array(x, dtype=jnp.float64)
    for run in (f, jax.jit(f)):
        got = outcome(run, x, w)
        # Checks that fail in one step report in no fixed order unless the loop
        # collects them.
        if name in ("until", "store", "mixed") and isinstance(expected, str):
            assert isinstance(got, str), (name, x, got, expected)
        else:
            both_nan = got != got and expected != expected
            assert got == expected or both_nan, (name, x, got, expected)

# The number carried for the checks has no derivative, and each lane its own.
x = jnp.array([[1.5, 2.5], [2.5, 3.5]])
for name in ("plain", "until", "store", "mixed"):
    f = getattr(picked, name)
    got = jax.jit(jax.vmap(jax.grad(f), in_axes=(0, None)))(x, w)
    np.testing.assert_allclose(got, w[jnp.floor(x).astype(int) - 1])
    np.testing.assert_allclose(jax.vmap(f, in_axes=(0, None))(x, w), [f(v, w) for v in x])
bad = jnp.array([[1.5, 2.5], [2.5, jnp.nan]])
assert outcome(lambda v: jax.jit(jax.vmap(picked.plain, in_axes=(0, None)))(v, w).sum(), bad) == "InexactError"
""")
            @test success(pipeline(`$RK_JAX_PYTHON $driver`; stdout, stderr))
        end
    else
        @test_skip rk_jax_available()
    end
end
end
