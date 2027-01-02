module JAXFirstLastTests

# `first(v, n)` and `last(v, n)` of a vector, and the `range` keyword calls
# Base's definitions make, `range(firstindex(v); length = m)` and
# `range(; stop = lastindex(v), length = m)`, in `jax_source` modules. Their
# refusal, "keyword arguments to `range` have no JAX translation", named a
# call the author never wrote: BayesianRegressionModels' intrinsic
# second-order walk takes `first(transformed, n)` and `last(differences, n - 2)`
# (snag jax-source-of-fi-68fd3740).

using ReactiveKernels, Test
include("jax_python.jl")

# The walk's shape: a vector one longer than the data, its first `n`
# entries, and the last `n - 2` of those, with `n` the data's length.
@kernel leading(x::Vector{Float64}, steps::Vector{Float64}) = begin
    n = length(steps)
    d = first(x, n)
    r = last(d, n - 2)
    total = sum(abs2, d) + 3.0 * sum(r) + last(x)
    return total
end
# A count that is data: bound, it is the prepared scalar a range takes.
@kernel counted(x::Vector{Float64}, n::Int) = begin
    total = sum(abs2, first(x, n)) + 2.0 * sum(last(x, n))
    return total
end
# `range` with keywords written in the kernel.
@kernel ranged(x::Vector{Float64}) = begin
    m = length(x) - 2
    a = x[range(2; length = m)]
    b = x[range(; stop = length(x), length = 2)]
    c = x[range(1; step = 2, length = 2)]
    d = x[range(; stop = 2, step = -1, length = 2)]
    e = x[range(2, length(x); step = 3)]
    f = x[range(; length = 2)]
    total = sum(a) + 2.0 * sum(b) + 3.0 * sum(c) + 5.0 * sum(d) + 7.0 * sum(e) + 11.0 * sum(f)
    return total
end
# The leading entries of each ragged row, at most its own length.
@kernel row_heads(x::Vector{Vector{Float64}}) = begin
    lp = plate(x) do row
        sum(first(row, 2)) + 10.0 * sum(last(row, 1))
    end
    total = sum(lp)
    return total
end
# Data alone: `prepare_data` takes the ends of `table` and passes them.
@kernel table_ends(u::Vector{Float64}, table::Vector{Int}) = begin
    total = sum(u[first(table, 2)]) + 2.0 * sum(u[last(table, 2)])
    return total
end
@kernel float_range(x::Vector{Float64}) = begin
    total = sum(x) * sum(range(1, 10; length = 4))
end
@kernel float_start(x::Vector{Float64}) = begin
    total = sum(x) * sum(range(0.5; length = 3))
end

# The gradient of `leading` by `x`: entries past `n` reach only `last(x)`.
function leading_slope(x, steps)
    n = length(steps)
    g = zeros(length(x))
    g[1:n] .= 2 .* x[1:n]
    g[3:n] .+= 3.0
    g[end] += 1.0
    g
end

@testset "jax_source: first(v, n) and last(v, n)" begin
    x, steps = [0.5, -1.0, 2.0, 0.25, 1.5, -0.75], [1.0, 2.0, 3.0, 4.0, 5.0]
    native = prepare(leading; have = (:x, :steps), want = :total)
    src = jax_source(leading; have = (:x, :steps), want = :total)
    # The ends come from the arrays' shapes while JAX traces: no length of
    # the data is written into the module, which is the same for any data.
    bound(s) = jax_source(leading; have = (:x, :steps), want = :total, data = (; steps = s))
    @test string(bound(steps)) == string(bound(repeat(steps, 40)))
    # Julia's own refusals stay.
    @test_throws ArgumentError prepare(counted; have = (:x, :n), want = :total)(x, -1)
    @test_throws "floating-point range" jax_source(float_range; have = (:x,), want = :total)
    @test_throws "`range` with a `start` of type `Float64`" jax_source(
        float_start; have = (:x,), want = :total)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON unset: first(v, n) parity"
    else
        got = rk_jax_evaluate(src, :kernel, (x, steps); grad = :joint)
        @test got.value ≈ native(x, steps)
        @test got.joint_value ≈ native(x, steps)
        @test got.grad ≈ leading_slope(x, steps)
        # A longer walk, with the same module.
        x2, steps2 = [0.1 * k for k in 1:31], ones(30)
        got = rk_jax_evaluate(src, :kernel, (x2, steps2); grad = :joint)
        @test got.value ≈ native(x2, steps2)
        @test got.grad ≈ leading_slope(x2, steps2)
        # With the walk's data bound, `n` is a prepared scalar.
        got = rk_jax_evaluate(bound(steps), :kernel, (x, steps); grad = :joint, prepare = :arguments)
        @test got.value ≈ native(x, steps)
        @test got.grad ≈ leading_slope(x, steps)
        # A bound count: in range, past the length (the whole vector, as
        # `min(n, length(x))` gives) and zero (no entries).
        cnative = prepare(counted; have = (:x, :n), want = :total)
        for n in (3, 10, 0)
            csrc = jax_source(counted; have = (:x, :n), want = :total, data = (; n))
            got = rk_jax_evaluate(csrc, :kernel, (x, n); grad = :joint, prepare = :arguments)
            @test got.value ≈ cnative(x, n)
            @test got.grad ≈ [2 * x[k] * (k <= n) + 2.0 * (k > length(x) - n) for k in eachindex(x)]
        end
        # A negative count raises Julia's error while JAX traces (1.12 writes "non-negative").
        csrc = jax_source(counted; have = (:x, :n), want = :total, data = (; n = -1))
        @test_throws r"Number of elements must be non-?negative" rk_jax_evaluate(
            csrc, :kernel, (x, -1); prepare = :arguments)
        # Ragged rows count their own lengths, not their padding.
        rows = [[1.0, 2.0, 3.0], [4.0], [5.0, 6.0], Float64[]]
        hnative = prepare(row_heads; have = (:x,), want = :total)
        got = rk_jax_evaluate(jax_source(row_heads; have = (:x,), want = :total), :kernel, (rows,);
                              grad = :joint)
        @test got.value ≈ hnative(rows)
        @test got.grad[1:3] ≈ [[1.0, 1.0, 10.0], [11.0, 0.0, 0.0], [1.0, 11.0, 0.0]]
        @test all(iszero, got.grad[4])
        # `prepare_data` reads the ends of a data table.
        u, table = [1.0, 2.0, 4.0, 8.0, 16.0], [5, 1, 3]
        tsrc = jax_source(table_ends; have = (:u, :table), want = :total, data = (; table))
        got = rk_jax_evaluate(tsrc, :kernel, (u, table); grad = :joint, prepare = :arguments)
        @test got.value ≈ prepare(table_ends; have = (:u, :table), want = :total)(u, table)
        @test got.grad ≈ [3.0, 0.0, 2.0, 0.0, 1.0]
        rnative = prepare(ranged; have = (:x,), want = :total)
        rsrc = jax_source(ranged; have = (:x,), want = :total)
        for v in (x, [0.1 * k for k in 1:9])
            got = rk_jax_evaluate(rsrc, :kernel, (v,); grad = :joint)
            @test got.value ≈ rnative(v)
            @test got.grad ≈ rk_fd_gradient(u -> rnative(u), v) rtol = 1e-6
        end
    end
end

end
