using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

@traceable function jax_scan_bound_repeat(a, n)
    state = (a, a / 3)
    for i in 2:n
        state = (0.5 * state[1] + a, state[2] + a / 7)
    end
    state[1] + state[2]
end
@traceable function jax_scan_bound_indexed(a, counts, j)
    state = (a, a / 3)
    for i in 2:counts[j]
        state = (0.5 * state[1] + a, state[2] + a / 7)
    end
    state[1] + state[2]
end
@traceable function jax_scan_bound_peak(counts)
    peak = 1
    for j in eachindex(counts)
        peak = max(peak, counts[j])
    end
    peak
end

@kernel jax_scan_bound_flat(a::Float64, counts::Vector{Int}) = begin
    path = scan(counts; init = 0.0) do acc, n
        next = acc + jax_scan_bound_repeat(a, n)
        (next, next)
    end
    total = sum(path)
    total
end
@kernel jax_scan_bound_rows(a::Float64, counts::Vector{Vector{Int}}) = begin
    cells = plate(counts) do ns
        path = scan(ns; init = 0.0) do acc, n
            next = acc + jax_scan_bound_repeat(a, n)
            (next, next)
        end
        sum(path)
    end
    total = sum(cells)
    total
end
@kernel jax_scan_bound_history(a::Float64, counts::Vector{Int}) = begin
    path = scan(counts; init = 0.0, history = 0.0) do acc, n, earlier
        next = acc + jax_scan_bound_repeat(a, n)
        (next, next)
    end
    total = sum(path)
    total
end
@kernel jax_scan_bound_indices(a::Float64, counts::Vector{Vector{Int}}) = begin
    cells = plate(counts) do ns
        path = scan(eachindex(ns), Ref(ns); init = 0.0) do acc, j, ns
            next = if ns[j] > 1
                acc + jax_scan_bound_indexed(a, ns, j)
            else
                acc
            end
            (next, next)
        end
        sum(path)
    end
    total = sum(cells)
    total
end
@kernel jax_scan_bound_maximum(a::Float64, counts::Vector{Vector{Int}}) = begin
    cells = plate(counts) do ns
        peak = jax_scan_bound_peak(ns)
        path = scan(ns, Ref(peak); init = 0.0) do acc, n, peak
            next = acc + jax_scan_bound_repeat(a, peak)
            (next, next)
        end
        sum(path)
    end
    total = sum(cells)
    total
end
@kernel jax_scan_bound_pairs(a::Float64, starts::Vector{Vector{Int}},
                            stops::Vector{Vector{Int}}) = begin
    cells = plate(starts, stops) do firsts, lasts
        path = scan(firsts, lasts; init = 0.0) do acc, lo, hi
            next = begin
                out = acc
                for j in lo:hi
                    out = out + a * j
                end
                out
            end
            (next, next)
        end
        sum(path)
    end
    total = sum(cells)
    total
end
@kernel jax_scan_bound_crossrows(a::Float64, starts::Vector{Vector{Int}},
                                stops::Vector{Vector{Int}}) = begin
    path = scan(eachindex(starts[1]), Ref(starts), Ref(stops); init = 0.0) do acc, j, starts, stops
        lo = starts[1][j]
        hi = stops[2][j]
        next = begin
            out = acc
            for j in lo:hi
                out = out + a * j
            end
            out
        end
        (next, next)
    end
    total = sum(path)
    total
end

# JAX runs the steps of every row until the longest row ends. A shorter row's
# remaining steps read past its end, where native code takes no step.
@traceable jax_scan_bound_entry(v, j) = 2.0 * v[j]
@traceable function jax_scan_bound_while(v)
    i = 0
    total = 0.0
    while total < 3.0 && i < length(v)
        total = total + jax_scan_bound_entry(v, i + 1)
        i = i + 1
    end
    total
end
@kernel jax_scan_bound_helper(a::Float64, rows::Vector{Vector{Float64}}) = begin
    cells = plate(rows) do row
        path = scan(eachindex(row), Ref(row); init = 0.0) do acc, j, row
            next = acc + a * jax_scan_bound_entry(row, j)
            (next, next)
        end
        sum(path)
    end
    total = sum(cells)
    total
end
@kernel jax_scan_bound_stopping(a::Float64, rows::Vector{Vector{Float64}}) = begin
    cells = plate(rows) do row
        a * jax_scan_bound_while(row)
    end
    total = sum(cells)
    total
end
@kernel jax_scan_bound_past_end(a::Float64, rows::Vector{Vector{Float64}}) = begin
    cells = plate(rows) do row
        path = scan(eachindex(row), Ref(row); init = 0.0) do acc, j, row
            next = acc + a * row[j + 1]
            (next, next)
        end
        sum(path)
    end
    total = sum(cells)
    total
end

# The check of a domain, inline and inside helpers that other callers share: a
# broadcast function, a scalar rule and a derivative rule. A shorter row's
# remaining steps compute on padding, where `x - 0.4` is negative.
@traceable jax_scan_bound_log(x) = log(x - 0.4)
@traceable function jax_scan_bound_thrown(x)
    x < 0.4 && throw(ArgumentError("too small"))
    x - 0.4
end
@kernel jax_scan_bound_root(x::Float64, y::Float64) = begin
    value::Float64 = x + sqrt(y)
    dx::Float64 = one(x)
    dy::Float64 = 0.5 / sqrt(y)
    return value, dx, dy
end
const JAX_SCAN_BOUND_ROOT = scalar_derivative_rule(jax_scan_bound_root; primal = :value,
    partials = (x = :dx, y = :dy), name = :jax_scan_bound_root_rule)
@kernel jax_scan_bound_logsum(x::Vector{Float64}, dx::Vector{Float64}, bar::Float64) = begin
    y = sum(log.(x))
    tangent = sum(dx ./ x)
    cotangent = bar ./ x
    return y, tangent, cotangent
end
const JAX_SCAN_BOUND_LOGSUM = derivative_rule(jax_scan_bound_logsum; primal = :y,
    directions = (x = :dx,), tangent = :tangent, covector = :bar, cotangents = (x = :cotangent,),
    name = :jax_scan_bound_logsum_rule)
for (name, term) in ((:inline, :(log(x - 0.4))),
                     (:helper, :(jax_scan_bound_log(x))),
                     (:broadcast, :(sum(jax_scan_bound_log.([x, x + 1.0])))),
                     (:thrown, :(sum(jax_scan_bound_thrown.([x, x + 1.0])))),
                     (:scalar_rule, :(JAX_SCAN_BOUND_ROOT(1.0, x - 0.4))),
                     (:derivative_rule, :(JAX_SCAN_BOUND_LOGSUM([x - 0.4, x]))),
                     (:quotient, :(1.0 / x)), (:linear, :x))
    @eval @kernel $(Symbol(:jax_scan_bound_domain_, name))(a::Float64, rows::Vector{Vector{Float64}}) = begin
        cells = plate(rows) do row
            path = scan(row; init = 0.0) do acc, x
                next = acc + a * $term
                (next, next)
            end
            sum(path)
        end
        total = sum(cells)
        total
    end
end

@testset "jax_source: checks in helpers hold once a row's own steps end" begin
    have = (:a, :rows)
    if !rk_jax_available()
        @test_skip false
    else
        for k in (jax_scan_bound_domain_inline, jax_scan_bound_domain_helper,
                  jax_scan_bound_domain_broadcast, jax_scan_bound_domain_thrown,
                  jax_scan_bound_domain_scalar_rule, jax_scan_bound_domain_derivative_rule)
            f = prepare(k; have, want = :total)
            src = jax_source(k; have, want = :total)
            for rows in ([[1.0, 2.0, 3.0], [0.5]], [Float64[], [1.0]], [[0.5, 0.7]])
                r = rk_jax_evaluate(src, "kernel", (0.7, rows); grad = true)
                @test r.value ≈ f(0.7, rows) atol = 1e-12
                @test r.grad ≈ f(1.0, rows) atol = 1e-12
            end
            rows = [[1.0, 2.0], [0.3]]
            @test_throws Union{DomainError,ArgumentError} f(0.7, rows)
            @test_throws r"DomainError|too small" rk_jax_evaluate(src, "kernel", (0.7, rows))
        end
        # A padded step reaches the derivative no more than the value, also
        # without a check: `1 / x` on padding has an infinite derivative. A
        # step that adds and multiplies what it reads needs no branch for it.
        for (k, branches) in ((jax_scan_bound_domain_quotient, true), (jax_scan_bound_domain_linear, false))
            f = prepare(k; have, want = :total)
            src = jax_source(k; have, want = :total)
            @test occursin("jax.lax.cond(position", string(src)) == branches
            for rows in ([[1.0, 2.0, 3.0], [0.5]], [Float64[], [1.0]])
                r = rk_jax_evaluate(src, "kernel", (0.7, rows); grad = true)
                @test r.value ≈ f(0.7, rows) atol = 1e-12
                @test r.grad ≈ f(1.0, rows) atol = 1e-12
            end
        end
    end
end

@testset "jax_source: a row's checks hold once its own steps end" begin
    have = (:a, :rows)
    if !rk_jax_available()
        @test_skip false
    else
        data = ([[1.0, 2.0, 3.0], [0.5]], [[0.1], [0.2, 0.3, 0.4]], [[0.5, 0.5]], [Float64[], [1.0]])
        for k in (jax_scan_bound_helper, jax_scan_bound_stopping)
            f = prepare(k; have, want = :total)
            src = jax_source(k; have, want = :total)
            for rows in data
                # JAX reverses no `while` loop.
                r = rk_jax_evaluate(src, "kernel", (0.7, rows); grad = k === jax_scan_bound_helper)
                @test r.value ≈ f(0.7, rows) atol = 1e-12
                k === jax_scan_bound_helper && @test r.grad ≈ f(1.0, rows) atol = 1e-12
            end
        end
        # A step that native code takes still raises.
        f = prepare(jax_scan_bound_past_end; have, want = :total)
        src = jax_source(jax_scan_bound_past_end; have, want = :total)
        for rows in data
            @test_throws BoundsError f(0.7, rows)
            @test_throws "BoundsError" rk_jax_evaluate(src, "kernel", (0.7, rows))
        end
    end
end

# A `for` loop whose ends are data of its cell. JAX runs its body for every cell
# until the longest loop ends: a finished cell's index stays one past its own
# last step, which may be past its row.
@traceable function jax_scan_bound_until(a, row, lo, hi)
    t = a
    for i in lo:hi
        row[i] > 4.0 && break
        t += a * row[i]
    end
    t
end
for (name, loop) in (
        (:rows, :(for i in lo:hi; t += a * row[i]; end)),
        (:helper, :(for i in lo:hi; t += a * jax_scan_bound_entry(row, i); end)),
        (:start, :(for i in lo:2; t += a * row[i]; end)),
        (:until, :(t = jax_scan_bound_until(a, row, lo, hi))),
        (:nested, :(for i in lo:hi; for j in i:hi; t += a * row[j]; end; end)),
        (:shrinking, :(n = hi; for i in lo:n; t += a * row[i]; n -= 1; end)),
        (:past_end, :(for i in lo:hi; t += a * row[i + 1]; end)))
    @eval @kernel $(Symbol(:jax_scan_bound_loop_, name))(a::Float64, rows::Vector{Vector{Float64}},
            los::Vector{Int}, his::Vector{Int}) = begin
        cells = plate(rows, los, his) do row, lo, hi
            s = begin
                t = a
                $loop
                t
            end
            s
        end
        total = sum(cells)
        total
    end
end

@testset "jax_source: a counted loop's checks hold once its own steps end" begin
    have = (:a, :rows, :los, :his)
    if !rk_jax_available()
        @test_skip false
    else
        rows = [[2.0, 5.0], Float64[], [3.0]]
        # Cells that take different numbers of steps, up to the end of their row.
        steps = ((ones(Int, 3), [1, 0, 1]), (ones(Int, 3), [2, 0, 1]), ([3, 1, 1], [2, 0, 1]))
        for k in (jax_scan_bound_loop_rows, jax_scan_bound_loop_helper,
                  jax_scan_bound_loop_until, jax_scan_bound_loop_nested)
            f = prepare(k; have, want = :total)
            src = jax_source(k; have, want = :total)
            for (los, his) in steps
                @test rk_jax_evaluate(src, "kernel", (0.7, rows, los, his)).value ≈
                    f(0.7, rows, los, his) atol = 1e-12
            end
            # A step the cell takes still raises, in the longest row (unless the
            # loop has stopped before it), in a shorter one and in an empty one.
            stopped = k === jax_scan_bound_loop_until
            stopped && @test rk_jax_evaluate(src, "kernel", (0.7, rows, ones(Int, 3), [3, 0, 1])).value ≈
                f(0.7, rows, ones(Int, 3), [3, 0, 1]) atol = 1e-12
            for his in (stopped ? ([1, 0, 2], [1, 1, 1]) : ([3, 0, 1], [1, 0, 2], [1, 1, 1]))
                @test_throws BoundsError f(0.7, rows, ones(Int, 3), his)
                @test_throws "BoundsError" rk_jax_evaluate(src, "kernel", (0.7, rows, ones(Int, 3), his))
            end
        end
        # The range keeps the end it had when the loop started.
        f = prepare(jax_scan_bound_loop_shrinking; have, want = :total)
        src = jax_source(jax_scan_bound_loop_shrinking; have, want = :total)
        @test rk_jax_evaluate(src, "kernel", (0.7, rows, ones(Int, 3), [2, 0, 1])).value ≈
            f(0.7, rows, ones(Int, 3), [2, 0, 1]) atol = 1e-12
        # Only the start is data: a cell starting past the end takes no step.
        f = prepare(jax_scan_bound_loop_start; have, want = :total)
        src = jax_source(jax_scan_bound_loop_start; have, want = :total)
        for los in ([1, 3, 3], [2, 3, 4], [3, 3, 3])
            @test rk_jax_evaluate(src, "kernel", (0.7, rows, los, [0, 0, 0])).value ≈
                f(0.7, rows, los, [0, 0, 0]) atol = 1e-12
        end
        @test_throws BoundsError f(0.7, rows, [1, 3, 2], [0, 0, 0])
        @test_throws "BoundsError" rk_jax_evaluate(src, "kernel", (0.7, rows, [1, 3, 2], [0, 0, 0]))
        # A read one past the index raises on the last step native code takes.
        f = prepare(jax_scan_bound_loop_past_end; have, want = :total)
        src = jax_source(jax_scan_bound_loop_past_end; have, want = :total)
        @test rk_jax_evaluate(src, "kernel", (0.7, rows, ones(Int, 3), [1, 0, 0])).value ≈
            f(0.7, rows, ones(Int, 3), [1, 0, 0]) atol = 1e-12
        for his in ([2, 0, 0], [1, 0, 1])
            @test_throws BoundsError f(0.7, rows, ones(Int, 3), his)
            @test_throws "BoundsError" rk_jax_evaluate(src, "kernel", (0.7, rows, ones(Int, 3), his))
        end
    end
end

@testset "jax_source: prepared bounds through scans and ragged cells" begin
    have = (:a, :counts)
    rows = [[2, 4], [1], Int[]]
    kernels = (jax_scan_bound_rows, jax_scan_bound_indices, jax_scan_bound_maximum)
    for k in (jax_scan_bound_flat, kernels...)
        data = k === jax_scan_bound_flat ? (; counts = rows[1]) : (; counts = rows)
        src = jax_source(k; have, want = :total, data)
        @test occursin("jax.lax.scan", string(src))
        @test occursin("jax.lax.fori_loop", string(src))
        @test occursin("_rk_bound_max", string(src))
        @test !occursin("= jax.lax.while_loop(", string(src))
    end
    pairs = jax_source(jax_scan_bound_pairs; have = (:a, :starts, :stops), want = :total,
                       data = (; starts = [[2, 8], [4]], stops = [[3, 7], [6]]))
    @test occursin("_rk_bound_span", string(pairs))

    if !rk_jax_available()
        @test_skip false
    else
        @testset "ragged kernel $kind" for (kind, k) in enumerate(kernels)
            f = prepare(k; have, want = :total)
            src = jax_source(k; have, want = :total, data = (; counts = rows))
            for counts in (rows, [[1, 0], Int[]], [Int[], Int[]], Vector{Int}[],
                           [fill(13, 17), [3, 5]])
                # Neither data values nor the number of rows/steps replicates source.
                @test string(jax_source(k; have, want = :total, data = (; counts))) == string(src)
                for mode in (true, :arguments)
                    r = rk_jax_evaluate(src, "kernel", (0.7, counts); prepare = mode, grad = true)
                    @test r.value ≈ f(0.7, counts) atol = 1e-12
                    # This recurrence is linear in a, so f(1) is its exact derivative.
                    @test r.grad ≈ f(1.0, counts) atol = 1e-12
                end
            end
        end
        for k in (jax_scan_bound_flat, jax_scan_bound_history)
            f = prepare(k; have, want = :total)
            src = jax_source(k; have, want = :total, data = (; counts = rows[1]))
            for counts in ([2, 4, 1], Int[], [1], fill(19, 23))
                r = rk_jax_evaluate(src, "kernel", (0.7, counts); prepare = :arguments, grad = true)
                @test r.value ≈ f(0.7, counts) atol = 1e-12
                @test r.grad ≈ f(1.0, counts) atol = 1e-12
            end
        end
        f = prepare(jax_scan_bound_pairs; have = (:a, :starts, :stops), want = :total)
        starts, stops = [[2, 8], [4], Int[]], [[3, 7], [6], Int[]]
        r = rk_jax_evaluate(pairs, "kernel", (0.7, starts, stops); prepare = :arguments, grad = true)
        @test r.value ≈ f(0.7, starts, stops)
        @test r.grad ≈ f(1.0, starts, stops)
        # Same column, different rows: paired spans would bound 1:102 by
        # just three steps. Preserve both row selections in the provenance.
        starts, stops = [[1], [100]], [[2], [102]]
        crossed = jax_source(jax_scan_bound_crossrows;
            have = (:a, :starts, :stops), want = :total, data = (; starts, stops))
        @test !occursin("_rk_bound_span", string(crossed))
        r = rk_jax_evaluate(crossed, "kernel", (0.7, starts, stops);
                            prepare = :arguments, grad = true)
        @test r.value ≈ 0.7 * sum(1:102)
        @test r.grad ≈ sum(1:102)
        mktempdir() do dir
            write(joinpath(dir, "model.py"), jax_source(jax_scan_bound_rows;
                have, want = :total, data = (; counts = rows)))
            write(joinpath(dir, "check.py"), raw"""
import jax
import numpy as np
import model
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
inventories = []
for n in (2, 17, 53):
    data = model.prepare_data(counts=[np.full(n, n, dtype=np.int64), np.array([3])])
    f = lambda a: model.kernel(a, **data)
    names = primitives(jax.make_jaxpr(jax.grad(f))(0.7))
    assert 'while' not in names and names.count('scan') >= 4, names
    inventories.append((len(names), names.count('scan')))
assert len({scans for _, scans in inventories}) == 1, inventories
assert max(size for size, _ in inventories) <= 2 * min(size for size, _ in inventories), inventories
print('RETAINED_SCAN_BODIES', inventories)
""")
            output = read(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`; dir), String)
            @test occursin("RETAINED_SCAN_BODIES", output)
            println(output)
        end
    end
end

# What a scan gives back is stored for its longest row. The entries past a shorter
# row's end repeat its last one, as those of any row do: a function of them is
# evaluated there, and what it gives there reaches neither the value nor a slope.
const ScanRows = Vector{Vector{Float64}}
for (name, step, output, after, more) in (
        (:state_divided, :(st * 0.5 + abs(p) * q), :n, :(sum(a ./ h)), ()),
        (:state_checked, :(st * 0.5 + abs(p) * q), :n, :(sum(map(p -> log(p - 0.1), h))), ()),
        (:state_polynomial, :(st + p * q), :n, :(sum(sqrt.(h))), ()),
        (:state_joined, :(st * 0.5 + abs(p) * q), :n, :(sum(a ./ vcat(a, h))), ()),
        (:state_after_first, :(st * 0.5 + abs(p) * q), :n, :(sum(a ./ h)), (:include_init => true,)),
        (:output_divided, :(st * 0.5 + abs(p) * q), :(exp(-n) + q), :(sum(a ./ h)), ()),
        (:output_checked, :(st * 0.5 + abs(p) * q), :(2n + 1), :(sum(map(p -> log(p - 0.1), h))), ()),
        (:output_polynomial, :(st + p * q), :(n * q), :(sum(sqrt.(h))), ()),
        (:output_joined, :(st * 0.5 + abs(p) * q), :(n + q), :(sum(a ./ vcat(a, h))), ()),
        (:output_after_first, :(st * 0.5 + abs(p) * q), :(n + q), :(sum(a ./ h)), (:include_init => true,)),
        (:output_record, :(st * 0.5 + abs(p) * q), :((; u = n, w = exp(-n))), :(sum(map(r -> a / r.u + log(r.w), h))), ()))
    options = Expr(:parameters, Expr(:kw, :init, :a), (Expr(:kw, k, v) for (k, v) in more)...)
    @eval @kernel $(Symbol(:jax_scan_bound_, name))(x::Float64, rows::ScanRows) = begin
        cells = plate(rows, Ref(x)) do y, a
            h = $(Expr(:do, Expr(:call, :scan, options, :y, :(Ref(a))), :((st, p, q) -> begin
                n = $step
                (n, $output)
            end)))
            $after
        end
        total = sum(cells)
    end
end
@kernel jax_scan_bound_with_history(x::Float64, rows::ScanRows) = begin
    cells = plate(rows, Ref(x)) do y, a
        h = scan(y, Ref(a); init = a, history = a) do st, p, q, past
            n = st * 0.5 + abs(p) * q
            (n, n + past[1])
        end
        sum(a ./ h)
    end
    total = sum(cells)
end

# A guarded read of a table: `:padded` runs one scan for all rows together.
@kernel jax_scan_bound_all_rows(x::Float64, rows::ScanRows) = begin
    cells = plate(rows, Ref(x)) do y, a
        kinds = map(p -> p > 0 ? 3 : 1, y)
        entries = map(p -> 1, y)
        offsets = plate(y, Ref(a)) do p, b
            (b * abs(p), 2b * p)
        end
        h = scan(kinds, entries, Ref(offsets), Ref(a); init = 0.5) do st, kind, j, table, b
            moved = 0.75 * st + b
            n = kind == 3 ? moved + table[j][1] : moved
            (n, 2n + 1)
        end
        sum(map(p -> log(p - 0.1), h))
    end
    total = sum(cells)
end
# No scan, but a number of each row: what is behind a row's end belongs to another row.
@kernel jax_scan_bound_row_number(x::Float64, rows::ScanRows) = begin
    cells = plate(rows, Ref(x)) do y, a
        least = minimum(vcat(10.0, y)) - 0.5
        sum(map(p -> log(a * (p - least)), y))
    end
    total = sum(cells)
end

@testset "jax_source: a scan's output past a short row's end" begin
    if !rk_jax_available()
        @test_skip false
    else
        kernels = [name => getfield(@__MODULE__, Symbol(:jax_scan_bound_, name)) for name in (
            :state_divided, :state_checked, :state_polynomial, :state_joined, :state_after_first, :output_divided, :output_checked,
            :output_polynomial, :output_joined, :output_after_first, :output_record, :with_history, :all_rows, :row_number)]
        rows = [[3.0, -2.0], [1.0, 1.0, 1.0, 1.0], [2.5], Float64[], [0.5, 1.0, 1.5]]
        jobs = [(; name, kernel, layout) for (name, kernel) in kernels for layout in (:padded, :groups, :chains)]
        sources = Dict((name, layout) => jax_source(kernel; have = (:x, :rows), want = :total, data = (:rows,), plate_layout = layout)
                       for (name, kernel) in kernels for layout in (:padded, :groups, :chains))
        got = rk_jax_evaluate_cases([(; src = sources[j.name, j.layout], args = (0.7, rows), grad = true, prepare = true) for j in jobs])
        for (j, g) in zip(jobs, got)
            f = prepare(j.kernel; have = (:x, :rows), want = :total)
            @testset "$(j.name), $(j.layout)" begin
                @test haskey(g, :value) && isapprox(g.value, f(0.7, rows); rtol = 1e-12)
                @test haskey(g, :grad) && isapprox(g.grad, only(rk_fd_gradient(u -> f(u[1], rows), [0.7])); rtol = 1e-5, atol = 1e-6)
            end
        end
    end
end
