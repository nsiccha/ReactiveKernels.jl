module JAXGeneratorRangeTests
using ReactiveKernels, Test
include("jax_python.jl")

# Only x moves with i. The much shorter vector b is indexed by the
# enclosing loop, and the second read of x is shifted by another input.
@traceable function lagged(x, b, m, n, lag)
    total = 0.0
    for k in 1:m
        s = sum((x[(k - 1) * n + i] - b[k]) * (x[(k - 1) * n + i + lag] - b[k])
                for i in 1:n-lag; init = 0.0)
        total = total + s / n
    end
    total / m
end
@kernel blocks(x::Vector{Float64}, b::Vector{Float64}, m::Int, n::Int, lag::Int) = begin
    total = lagged(x, b, m, n, lag)
end
@kernel prefix(x::Vector{Float64}, n::Int) = begin
    total = sum(sqrt(x[i]) for i in 1:n; init = 2.0)
end
@kernel pairsum(x::Vector{Float64}, n::Int, lag::Int) = begin
    total = sum(x[i] * x[i + lag] for i in 1:n-lag; init = 0.0)
end
@kernel window(x::Vector{Float64}, a::Int, b::Int) = begin
    total = prod(x[i] for i in a:b; init = 2.0)
end
@kernel extremes(x::Vector{Float64}, n::Int) = begin
    total = maximum(x[i] for i in 1:n; init = -Inf) + minimum(x[i] for i in 1:n; init = 1.5)
end
@kernel largest(x::Vector{Float64}, n::Int) = begin
    total = maximum(x[i] for i in 1:n)
end
@kernel scaled(s::Float64, x::Vector{Float64}, n::Int) = begin
    peak = maximum(x[i] for i in 1:n; init = -Inf)
    total = s * peak
end
@kernel filtered(x::Vector{Float64}, keep::Vector{Bool}, n::Int) = begin
    total = maximum(x[i] for i in 1:n if keep[i]; init = -Inf)
end
@kernel rectangle(x::Matrix{Float64}, m::Int, n::Int) = begin
    total = sum(x[i, j] for i in 1:m, j in 1:n; init = 1.0)
end
@kernel columns(x::Matrix{Float64}, m::Int) = begin
    total = sum(x[i, j] for i in 1:m, j in axes(x, 2))
end
@kernel ragged(rows::Vector{Vector{Float64}}, stops::Vector{Int}) = begin
    parts = plate(rows, stops) do x, n
        sum(x[i] for i in 1:n; init = 0.0)
    end
    total = sum(parts)
end

# These all have valid executions with more iterations than entries.
# No truncation or spurious BoundsError is allowed (CONTRIBUTING.md,
# Data-dependent iteration and Lazy branches).
@kernel repeated(x::Vector{Float64}, n::Int) = begin
    total = sum(x[i - i + 1] for i in 1:n; init = 0.0)
end
@kernel skipped(x::Vector{Float64}, n::Int) = begin
    total = sum(x[i] for i in 1:n if i <= length(x); init = 0.0)
end
@kernel conditional(x::Vector{Float64}, n::Int) = begin
    total = sum((i <= length(x) ? x[i] : 1.0) for i in 1:n; init = 0.0)
end

@testset "a required indexed read bounds the generator" begin
    have = (:x, :b, :m, :n, :lag)
    source = jax_source(blocks; have, want = :total)
    @test occursin("jax.vmap(", model_code(source))
    @test occursin("jnp.sum(", source.text)
    @test count("jax.lax.fori_loop(", source.text) == 1
    cases = NamedTuple[]
    add(name, kernel, have, args; grad = false, data = ()) =
        push!(cases, (; name, kernel, have, args, data, want = :total, grad))
    for (name, k) in (("repeated", repeated), ("skipped", skipped), ("conditional", conditional))
        try
            jax_source(k; have = (:x, :n), want = :total)
            add(name, k, (:x, :n), ([2.0], 5))
        catch err
            @test err isa JAXEmissionError && occursin("needs a static bound", sprint(showerror, err))
        end
    end
    add("shifted reads", blocks, have, (collect(1.0:8.0), [2.0, 5.0], 2, 4, 1))
    add("no pairs", blocks, have, (Float64[], Float64[], 2, 4, 4))
    add("invalid shifted read", blocks, have, (ones(7), zeros(2), 2, 4, 1))
    add("shifted gradient", pairsum, (:x, :n, :lag), ([1.0, 3.0, 5.0], 3, 1); grad = true)
    add("inactive derivative", prefix, (:x, :n), ([4.0, 0.0, -1.0], 1); grad = [0.25, 0.0, 0.0])
    add("empty axis", prefix, (:x, :n), (Float64[], 0))
    add("empty axis read", prefix, (:x, :n), (Float64[], 1))
    add("past storage", prefix, (:x, :n), ([4.0], 2))
    add("moving start", window, (:x, :a, :b), ([2.0, 3.0, 4.0], 2, 3); grad = true)
    add("empty window", window, (:x, :a, :b), ([2.0], 2, 1))
    add("extrema", extremes, (:x, :n), ([2.0, 4.0, 8.0], 2); grad = true)
    add("empty extrema", extremes, (:x, :n), (Float64[], 0))
    add("no initial value", largest, (:x, :n), ([2.0], 0))
    add("prepared maximum", scaled, (:s, :x, :n), (1.5, [3.0, 1.0], 2); data = (:x, :n), grad = true)
    add("filter reads every position", filtered, (:x, :keep, :n), ([-2.0], [true, false, false], 3))
    add("filter keeps nothing", filtered, (:x, :keep, :n), (Float64[], [false, true], 1))
    add("filter past storage", filtered, (:x, :keep, :n), ([2.0], [false], 2))
    add("two axes", rectangle, (:x, :m, :n), ([1.0 2.0; 3.0 4.0], 2, 1))
    add("empty product of ranges", rectangle, (:x, :m, :n), (zeros(1, 0), 9, 0))
    add("no columns, no init", columns, (:x, :m), (zeros(1, 0), 1))
    add("padded row", ragged, (:rows, :stops), ([[2.0, 3.0], Float64[], [4.0]], [1, 0, 1]))
    add("past logical row", ragged, (:rows, :stops), ([[2.0, 3.0], [4.0]], [2, 2]))
    rk_jax_test_cases(cases)
end

@testset "one traced body at different input sizes" begin
    source = jax_source(prefix; have = (:x, :n), want = :total)
    if !rk_jax_available()
        @test_skip false
    else
        mktempdir() do dir
            write(joinpath(dir, "prefix.py"), source.text)
            write(joinpath(dir, "window.py"), jax_source(window; have = (:x, :a, :b), want = :total))
            write(joinpath(dir, "check.py"), raw"""
import jax
import numpy as np
from prefix import kernel
import window

def roots(trace):
    count = 0
    for eqn in getattr(trace, 'jaxpr', trace).eqns:
        count += eqn.primitive.name == 'sqrt'
        for value in eqn.params.values():
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(child, 'jaxpr') or hasattr(child, 'eqns'):
                    count += roots(child)
    return count

run = jax.jit(jax.value_and_grad(kernel))
for size in (4, 400):
    x = np.full(size, 4.)
    for n in (0, 2, size):
        y, grad = run(x, n)
        assert y == 2 + 2*n
        np.testing.assert_array_equal(grad, (np.arange(size) < n) * .25)
for f in (kernel, jax.grad(kernel)):
    counts = [roots(jax.make_jaxpr(f)(np.ones(size), size)) for size in (4, 400)]
    assert counts[0] == counts[1] > 0, counts
limits = np.iinfo(np.int64)
assert jax.jit(window.kernel)(np.ones(2), limits.max, limits.min) == 2.
""")
            @test success(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`)
        end
    end
end

end
