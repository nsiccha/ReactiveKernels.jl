using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# Ranges whose ends are entries of the prepared data (snag
# jax-data-indexed-76ff8d4a): each record names an inclusive interval
# `starts[r]:stops[r]` of a series, possibly empty. JAX needs a static number
# of steps for `jax.grad`; `prepare_data` computes the longest interval's.

@kernel jax_ranges_loop(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    result = begin
        out = zeros(length(starts))
        for r in 1:length(starts)
            acc = 0.0
            for t in starts[r]:stops[r]
                acc = acc + x[t]
            end
            out[r] = acc
        end
        sum(abs2, out)
    end
    return result
end
# A generator reduction, a comprehension and a slice over the same ranges.
@kernel jax_ranges_forms(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    result = begin
        acc = 0.0
        for r in 1:length(starts)
            v = [x[t] * t for t in starts[r]:stops[r]]
            acc = acc + r * sum(x[t]^2 for t in starts[r]:stops[r]; init = 0.0) +
                sum(v) + length(v) + sum(abs2, x[starts[r]:stops[r]])
        end
        acc
    end
    return result
end
# A plate over the records: its cells' entries of `starts` and `stops` are
# one record's.
@kernel jax_ranges_plate(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    cells = plate(starts, stops) do a, b
        sum(x[t] for t in a:b; init = 0.0)
    end
    total = sum(abs2, cells)
    return total
end
# One data end: bounded by the least start or the largest stop. Shifted ends
# and ends bound to names first keep their bound.
@kernel jax_ranges_open(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    result = begin
        acc = 0.0
        for r in 1:length(starts)
            for t in starts[r]:length(x)
                acc = acc + r * x[t]
            end
            for t in 1:stops[r]
                acc = acc + x[t]^2
            end
            a = starts[r]
            b = stops[r]
            for t in (a + 1):(b + 1)
                acc = acc + r * x[t - 1]^3
            end
        end
        acc
    end
    return result
end
# Indexed writes: a step past the stop writes nothing.
@kernel jax_ranges_writes(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    result = begin
        y = zeros(length(x))
        for r in 1:length(starts)
            for t in starts[r]:stops[r]
                y[t] = y[t] + x[t] * r
            end
        end
        sum(abs2, y)
    end
    return result
end
# Nested ranges from a record's start to an element of its range, and a
# triangular loop from another loop's index.
@kernel jax_ranges_nested(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    result = begin
        acc = 0.0
        for r in 1:length(starts)
            for t in starts[r]:stops[r]
                for s in starts[r]:t
                    acc = acc + x[s] * x[t]
                end
            end
        end
        for i in 1:length(x)
            for j in i:length(x)
                acc = acc + x[i] * x[j] * j
            end
        end
        acc
    end
    return result
end
# A start that is a free integer input has no bound.
@kernel jax_ranges_free(x::Vector{Float64}, first::Int) = begin
    result = begin
        acc = 0.0
        for t in first:length(x)
            acc = acc + x[t]
        end
        acc
    end
    return result
end
# A comprehension from a static start past 1 to a padded row's length has
# as many entries as its range (it used to count from 1), and a slice of a
# padded row up to its length is a padded gather (it was refused).
@kernel jax_ranges_padded_tail(R::Vector{Vector{Float64}}) = begin
    cells = plate(R) do r
        s = begin
            v = [r[t] for t in 2:length(r)]
            sum(v) + 10.0 * length(v) + sum(abs2, r[1:length(r)]) + length(r[2:length(r)])
        end
        s
    end
    total = sum(cells)
    return total
end

# A step past an interval's stop reads nothing (a lazy branch): an empty
# interval whose stop is an entry where `log` has no finite derivative adds
# nothing to the value or the gradient, also in a plate cell.
@kernel jax_ranges_log(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    result = begin
        acc = 0.0
        for r in 1:length(starts)
            for t in starts[r]:stops[r]
                acc = acc + log(x[t])
            end
            acc = acc + sum(log(x[t]) for t in starts[r]:stops[r]; init = 0.0)
        end
        acc
    end
    return result
end
@kernel jax_ranges_log_cells(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    cells = plate(starts, stops) do a, b
        s = begin
            acc = 0.0
            for t in a:b
                acc = acc + log(x[t])
            end
            acc + sum(log(x[t]) for t in a:b; init = 0.0)
        end
        s
    end
    total = sum(cells)
    return total
end
# Loops and generators over no elements (todo 0v40v2g): JAX traces a loop's
# body even for no steps, so the module runs none, and a body's gathers from
# an empty array are never traced.
@kernel jax_ranges_none(x::Vector{Float64}, idx::Vector{Int}) = begin
    result = begin
        acc = 1.0
        y = zeros(2)
        for r in 1:length(idx)
            acc = acc + x[idx[r]]^2
            y[1] = y[1] + x[idx[r]]
        end
        acc + sum(abs2, y) + sum(x[idx[r]] for r in 1:length(idx); init = 0.0) +
            sum(x[i]^3 for i in idx; init = 0.0) + sum(x[i] for i in idx if i > 1; init = 0.0) +
            sum([x[idx[r]] for r in 1:length(idx)]; init = 0.0)
    end
    return result
end

# Ends that are an entry times a static integer, plus one (snag
# jax-source-range-9f5848e9): records of `n[r]` reads of two interleaved
# values each take the first `2 * n[r]` entries. The bound is the same
# function of the array's largest entry, or its least for a negative
# multiple (`length(x) - 2 * n[r] + 1`), or both where the multiple is a
# prepared integer whose sign is known only while tracing (`K * n[r]`).
@kernel jax_ranges_scaled(x::Vector{Float64}, n::Vector{Int}, K::Int) = begin
    result = begin
        acc = 0.0
        for r in 1:length(n)
            acc = acc + r * sum(abs2, x[1:2 * n[r]])
            for t in 1:(n[r] * 2 + 1)
                acc = acc + x[t]
            end
            acc = acc + sum(x[t]^2 for t in (length(x) - 2 * n[r] + 1):length(x); init = 0.0)
            acc = acc + r * sum(x[t] for t in 1:K * n[r]; init = 0.0)
        end
        acc
    end
    return result
end
# A plate cell's entry, and ends at one position with different multiples
# (`(2k + 1):(3k)`, bounded by the largest and least entries).
@kernel jax_ranges_scaled_plate(x::Vector{Float64}, n::Vector{Int}) = begin
    cells = plate(n) do k
        sum(abs2, x[1:2 * k]) + sum(x[t] for t in (2 * k + 1):(3 * k); init = 0.0)
    end
    total = sum(cells)
    return total
end
# Ends of one record with one multiple: twice the longest record's range.
@kernel jax_ranges_scaled_records(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    cells = plate(starts, stops) do a, b
        sum(x[t] for t in (2 * a - 1):(2 * b); init = 0.0)
    end
    total = sum(abs2, cells)
    return total
end
# A multiple of a padded row's length: twice its static limit.
@kernel jax_ranges_scaled_rows(x::Vector{Float64}, R::Vector{Vector{Float64}}) = begin
    cells = plate(R) do r
        sum(r) * sum(x[t] for t in 1:2 * length(r); init = 0.0)
    end
    total = sum(cells)
    return total
end
# Counted `while` loops to a padded row's length (snag
# jax-source-of-an-6bfaf24a: the stage loop of stopping-ratio ordinal evidence
# over thresholds computed in a plate cell). The value loop stops at the
# logical end and reverse AD uses a guarded scan to the row's capacity.
# A step past the length runs no body: there
# `log(length(r) - i)` would be `log` of zero or less, and its value and
# derivative would reach the result. Each leaves `i` where the `while` does,
# and stops at the data-dependent `k` inside the row through `ifelse`.
@traceable function jax_test_counted_row(r, a, k)
    total = zero(a)
    i = 0
    while i < length(r)
        j = i + 1
        total += ifelse(j <= k, log1p(a^2 * r[j]^2), zero(a)) + a * log(length(r) - i)
        i = i + 1
    end
    return total + i
end
@traceable function jax_test_counted_row_from_one(r, a)
    total = zero(a)
    i = 1
    while i <= length(r) - 1
        total += a * r[i + 1] - r[i]
        i += 1
    end
    return total * i
end
@kernel jax_ranges_counted_rows(x::Vector{Float64}, R::Vector{Vector{Float64}}, k::Vector{Int}) = begin
    cells = plate(R, k) do r, kk
        jax_test_counted_row(r, x[1], kk) + jax_test_counted_row_from_one(r, x[2])
    end
    total = sum(cells)
    return total
end
# A body that changes the limit, static or a padded length, is not counted:
# the `while` reads the new limit at every step, a range only the first.
@traceable function jax_test_shrinking_limits(r, a)
    total = zero(a)
    i = 0
    m = 3
    while i < m
        total += a * (i + 1)
        m = m - 1
        i = i + 1
    end
    i = 0
    n = length(r)
    while i < n
        total += r[i + 1]
        n = n - 1
        i = i + 1
    end
    return total
end
@kernel jax_ranges_shrinking_limits(a::Float64, R::Vector{Vector{Float64}}) = begin
    cells = plate(R) do r
        jax_test_shrinking_limits(r, a)
    end
    total = sum(cells)
    return total
end

const JAX_RANGES_KERNELS = (jax_ranges_loop, jax_ranges_forms, jax_ranges_plate, jax_ranges_open,
                            jax_ranges_writes, jax_ranges_nested)
_jax_ranges_want(k) = k === jax_ranges_plate ? :total : :result

@testset "jax_source: ranges whose ends are prepared data" begin
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    starts, stops = [2, 4, 4, 1, 5], [3, 4, 3, 5, 4]
    have = (:x, :starts, :stops)
    for k in JAX_RANGES_KERNELS
        src = jax_source(k; have, want = _jax_ranges_want(k), data = (; starts, stops))
        text = string(src)
        # Each dynamic range retains a prepared capacity for reverse AD.
        @test occursin("_rk_prepared[\"_rk_", text)
        @test !occursin("= jax.lax.while_loop(", text)
    end
    loop = jax_source(jax_ranges_loop; have, want = :result, data = (; starts, stops))
    @test occursin("_rk_prefix_fori(0, max(_rk_span_starts_stops + 1, 0), ", string(loop))
    prepare_data = first(loop.functions)
    @test prepare_data.name == "prepare_data"
    @test first.(prepare_data.outputs) == ["starts", "stops", "_rk_span_starts_stops"]
    entry = only(f for f in loop.functions if f.name == "kernel")
    @test "_rk_span_starts_stops" in first.(entry.inputs)
    open_ends = string(jax_source(jax_ranges_open; have, want = :result, data = (; starts, stops)))
    @test occursin("_rk_bound_min(_rk_prepared[\"starts\"])", open_ends)
    @test occursin("_rk_bound_max(_rk_prepared[\"stops\"])", open_ends)

    # A prepared start is static.
    @test occursin("jax.lax.fori_loop(first, ", string(jax_source(jax_ranges_free;
        have = (:x, :first), want = :result, data = (; first = 2))))

    if !rk_jax_available()
        @test_skip false
    else
        # A primal can use traced endpoints directly. The prepared variants
        # below also have the bounded iteration that reverse mode needs.
        dynamic = jax_source(jax_ranges_loop; have, want = :result)
        native = prepare(jax_ranges_loop; have, want = :result)
        for (s, e) in ((starts, stops), ([4], [2]))
            @test rk_jax_evaluate(dynamic, :kernel, (x, s, e)).value ≈ native(x, s, e)
        end
        dynamic_start = jax_source(jax_ranges_free; have = (:x, :first), want = :result)
        for start in (3, length(x) + 1)
            @test rk_jax_evaluate(dynamic_start, :kernel, (x, start)).value ≈ sum(x[start:end])
        end
        datasets = [(starts, stops), ([3, 5, 2], [2, 4, 1]), ([1, 5, 3], [1, 5, 3]),
                    (Int[], Int[])]
        for k in JAX_RANGES_KERNELS, (s, e) in datasets
            want = _jax_ranges_want(k)
            f = prepare(k; have, want)
            src = jax_source(k; have, want, data = (; starts = s, stops = e))
            for prepare_mode in (true, :arguments)
                r = rk_jax_evaluate(src, "kernel", (x, s, e); prepare = prepare_mode, grad = true)
                @test r.value ≈ f(x, s, e) rtol = 1e-12
                @test r.grad ≈ rk_fd_gradient(u -> f(u, s, e), x) rtol = 1e-6 atol = 1e-6
            end
        end
        R = [[1.0, 2.0, 3.0], [4.0], [5.0, 6.0]]
        tail = jax_source(jax_ranges_padded_tail; have = (:R,), want = :total)
        @test rk_jax_evaluate(tail, "kernel", (R,)).value ≈
            prepare(jax_ranges_padded_tail; have = (:R,), want = :total)(R)
        # Eager calls, and loops that are scans (not while loops) under
        # `jax.grad`.
        mktempdir() do dir
            write(joinpath(dir, "loop.py"), jax_source(jax_ranges_loop; have, want = :result,
                                                       data = (; starts, stops)))
            write(joinpath(dir, "check.py"), raw"""
import jax
import numpy as np
import loop
x = np.arange(1.0, 6.0)
prepared = loop.prepare_data(starts=np.array([2, 4, 4, 1, 5]), stops=np.array([3, 4, 3, 5, 4]))
assert int(prepared["_rk_span_starts_stops"]) == 4
assert float(loop.kernel(x, **prepared)) == 25.0 + 16.0 + 0.0 + 225.0 + 0.0
def primitives(jaxpr):
    jaxpr = getattr(jaxpr, 'jaxpr', jaxpr)
    names = []
    for eqn in jaxpr.eqns:
        names.append(eqn.primitive.name)
        for child in eqn.params.values():
            for part in child if isinstance(child, (tuple, list)) else (child,):
                if hasattr(part, 'jaxpr') or hasattr(part, 'eqns'):
                    names += primitives(part)
    return names
names = primitives(jax.make_jaxpr(jax.grad(lambda u: loop.kernel(u, **prepared)))(x))
assert 'while' not in names and names.count('scan') >= 2, names
print("EAGER_SCAN_OK")
""")
            output = read(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`; dir), String)
            @test occursin("EAGER_SCAN_OK", output)
        end
        # `log` at `x[2] = 0`, the stop of the empty interval `3:2`, which
        # Julia never reads: the derivative there is 0, not NaN.
        lx, ls, le = [2.0, 0.0, 3.0], [1, 3], [1, 2]
        for (k, want) in ((jax_ranges_log, :result), (jax_ranges_log_cells, :total))
            f = prepare(k; have, want)
            src = jax_source(k; have, want, data = (; starts = ls, stops = le))
            for prepare_mode in (true, :arguments)
                r = rk_jax_evaluate(src, "kernel", (lx, ls, le); prepare = prepare_mode, grad = true)
                @test r.value ≈ f(lx, ls, le)
                @test r.grad == [1.0, 0.0, 0.0]
            end
        end
    end
end

@testset "jax_source: ranges to a multiple of a prepared entry" begin
    x = collect(1.0:12.0)
    n, K = [1, 4, 0, 2], 3
    scaled = string(jax_source(jax_ranges_scaled; have = (:x, :n, :K), want = :result,
                               data = (; n, K)))
    # The prefix slice uses x's physical width and the row's logical length.
    # The other ranges use the prepared extremes.
    @test occursin(r"prefix_stop\w* = 2 \* n\[r - 1\]", plain_reads(scaled))
    @test occursin("max(2 * _rk_max_n + 1 - 1 + 1, 0)", scaled)
    @test occursin("-2 * _rk_max_n", scaled)
    @test occursin("max(K * _rk_max_n, K * _rk_min_n)", scaled)
    @test !occursin("= jax.lax.while_loop(", scaled)
    records = string(jax_source(jax_ranges_scaled_records; have = (:x, :starts, :stops),
                                want = :total, data = (; starts = [2, 4], stops = [3, 4])))
    @test occursin("jnp.arange(max(2 * _rk_span_starts_stops - (0 - 1) + 1, 0))", records)
    # A multiple of a padded row's length runs to that multiple of its limit.
    rows = string(jax_source(jax_ranges_scaled_rows; have = (:x, :R), want = :total))
    @test occursin("jnp.arange(1, 2 * r.shape[0] + 1)", rows)

    if !rk_jax_available()
        @test_skip false
    else
        have = (:x, :n, :K)
        f = prepare(jax_ranges_scaled; have, want = :result)
        g = prepare(jax_ranges_scaled_plate; have = (:x, :n), want = :total)
        for (n, K) in (([1, 4, 0, 2], 3), ([0, 0], -1), (Int[], 2), ([3], 0))
            src = jax_source(jax_ranges_scaled; have, want = :result, data = (; n, K))
            plate_src = jax_source(jax_ranges_scaled_plate; have = (:x, :n), want = :total,
                                   data = (; n))
            for prepare_mode in (true, :arguments)
                r = rk_jax_evaluate(src, "kernel", (x, n, K); prepare = prepare_mode, grad = true)
                @test r.value ≈ f(x, n, K) rtol = 1e-12
                @test r.grad ≈ rk_fd_gradient(u -> f(u, n, K), x) rtol = 1e-6 atol = 1e-6
                r = rk_jax_evaluate(plate_src, "kernel", (x, n); prepare = prepare_mode, grad = true)
                @test r.value ≈ g(x, n) rtol = 1e-12
                @test r.grad ≈ rk_fd_gradient(u -> g(u, n), x) rtol = 1e-6 atol = 1e-6
            end
        end
        h = prepare(jax_ranges_scaled_records; have = (:x, :starts, :stops), want = :total)
        xr = collect(1.0:10.0)
        for (s, e) in (([2, 4, 4, 1, 5], [3, 4, 3, 5, 4]), (Int[], Int[]))
            src = jax_source(jax_ranges_scaled_records; have = (:x, :starts, :stops),
                             want = :total, data = (; starts = s, stops = e))
            r = rk_jax_evaluate(src, "kernel", (xr, s, e); prepare = true, grad = true)
            @test r.value ≈ h(xr, s, e) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(u -> h(u, s, e), xr) rtol = 1e-6 atol = 1e-6
        end
        R = [[1.0, 2.0, 3.0], [4.0], [5.0, 6.0]]
        q = prepare(jax_ranges_scaled_rows; have = (:x, :R), want = :total)
        src = jax_source(jax_ranges_scaled_rows; have = (:x, :R), want = :total)
        r = rk_jax_evaluate(src, "kernel", (xr, R); grad = true)
        @test r.value ≈ q(xr, R) rtol = 1e-12
        @test r.grad ≈ rk_fd_gradient(u -> q(u, R), xr) rtol = 1e-6 atol = 1e-6
    end
end

@testset "jax_source: counted while loops to a padded row's length" begin
    have = (:x, :R, :k)
    text = string(jax_source(jax_ranges_counted_rows; have, want = :total))
    # Both logical loops have a bounded scan available to reverse AD.
    @test !occursin("= jax.lax.while_loop(", text)
    @test count(r"_rk_prefix_fori\(0, max\([^\n]*shape\[0\][^\n]*, 0\), ", text) == 2
    @test count("jax.lax.cond(kept", model_code(text)) == 2
    shrinking = string(jax_source(jax_ranges_shrinking_limits; have = (:a, :R), want = :total))
    @test count("jax.lax.while_loop(", shrinking) == 2
    @test !occursin("fori_loop", shrinking)
    if !rk_jax_available()
        @test_skip false
    else
        f = prepare(jax_ranges_counted_rows; have, want = :total)
        src = jax_source(jax_ranges_counted_rows; have, want = :total)
        x = [0.7, -1.3]
        for (R, k) in (([[1.0, 2.0, 3.0], [4.0], [5.0, -6.0]], [2, 1, 0]),
                       ([[1.0, 2.0, 3.0, 0.5], Float64[], [0.25, -2.0, 1.5]], [9, 0, 3]))
            r = rk_jax_evaluate(src, "kernel", (x, R, k); grad = true)
            @test r.value ≈ f(x, R, k) rtol = 1e-12
            @test r.grad ≈ rk_fd_gradient(u -> f(u, R, k), x) rtol = 1e-6 atol = 1e-6
        end
        g = prepare(jax_ranges_shrinking_limits; have = (:a, :R), want = :total)
        R = [[1.0, 2.0, 3.0], [4.0], Float64[], [5.0, -6.0, 7.0, 8.0, 9.0]]
        @test g(0.5, R) == 4 * 0.5 * 3 + 3.0 + 4.0 + (5.0 - 6.0 + 7.0)
        r = rk_jax_evaluate(jax_source(jax_ranges_shrinking_limits; have = (:a, :R), want = :total),
                            "kernel", (0.5, R))
        @test r.value ≈ g(0.5, R) rtol = 1e-12
    end
end

@testset "jax_source: loops and generators over no elements" begin
    f = prepare(jax_ranges_none; have = (:x, :idx), want = :result)
    x = [1.0, 2.0, 3.0]
    plain = jax_source(jax_ranges_none; have = (:x, :idx), want = :result)
    # The loop runs only for elements; a literal empty range emits none.
    @test occursin(r"jax\.lax\.fori_loop\(1, idx\.\w+ \+ 1, \w+, carry_init\) if 1 <= idx\.\w+ else carry_init",
                   string(plain))
    # An empty index vector skips the mapped read and its bounds check.
    @test occursin(r"_rk_vmap\(element\w*\)\(idx\) if 0 < idx\.shape\[0\] else jnp\.zeros\(\(0,\)",
                   string(plain))
    prepared = jax_source(jax_ranges_none; have = (:x, :idx), want = :result, data = (; idx = Int[]))
    if !rk_jax_available()
        @test_skip false
    else
        for idx in (Int[], [3, 1, 3])
            r = rk_jax_evaluate(plain, "kernel", (x, idx); grad = true)
            @test r.value ≈ f(x, idx)
            @test r.grad ≈ rk_fd_gradient(u -> f(u, idx), x) atol = 1e-6
            r = rk_jax_evaluate(prepared, "kernel", (x, idx); prepare = :arguments, grad = true)
            @test r.value ≈ f(x, idx)
        end
        # An empty `x` with a nonempty range still reads `x` (Julia's
        # BoundsError), as an empty plate's does (test_jax_empty_plate.jl).
        @test_throws BoundsError f(Float64[], [1])
        @test_throws ErrorException rk_jax_evaluate(plain, "kernel", (Float64[], [1]))
    end
end
