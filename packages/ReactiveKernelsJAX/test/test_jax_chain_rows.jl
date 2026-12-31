using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

@kernel function jax_row_trajectories(a::Float64, labels::Vector{Vector{Int}}, visits::Vector{Vector{Int}})
    totals = plate(labels, visits, Ref(a)) do keys, counts, scale
        history = scan(keys, counts, Ref(scale); init = 0.0) do state, k, c, x
            next = k > 0 ? state + x * c : state - x * c
            (next, next)
        end
        sum(history)
    end
    total = sum(totals)
    return total
end

@kernel function jax_terminal_rows(a::Float64, rows::Vector{Vector{Float64}})
    cells = plate(rows, Ref(a)) do row, x
        history = scan(row, Ref(x); init = x, include_init = true) do state, y, scale
            next = state * scale + y
            (next, next)
        end
        last(history)
    end
    total = sum(cells)
    return total
end

@testset "A terminal scan retains the initial state of empty rows" begin
    have = (:a, :rows)
    native = prepare(jax_terminal_rows; have, want = :total)
    src = jax_source(jax_terminal_rows; have, want = :total, data = (:rows,), plate_layout = :chains)
    @test occursin("= _rk_scan_events(", string(src))
    if rk_jax_available()
        for rows in ([Float64[], [1.5, 4.0], [-2.0]], [Float64[], Float64[]],
                     Vector{Float64}[], [[0.4, 1.0], [-0.2, 0.7]])
            a = 0.45
            derivative = sum(rows; init = 0.0) do row
                value, gradient = a, 1.0
                for y in row
                    value, gradient = value * a + y, gradient * a + value
                end
                gradient
            end
            r = rk_jax_evaluate(src, "kernel", (a, rows); prepare = :arguments, grad = true)
            @test r.value ≈ native(a, rows)
            @test r.grad ≈ derivative
        end
    end
end

# Each cell of the inner plate returns a row as long as the outer cell's.
@kernel function jax_rows_of_sites(ks::Vector{Float64}, ts::Vector{Vector{Float64}})
    cells = plate(ts, Ref(ks)) do t, factors
        sites = plate(factors) do k
            k .* t
        end
        sum(sites[1]) + sum(abs2, sites[2])
    end
    total = sum(cells)
    return total
end
@kernel function jax_records_of_sites(ks::Vector{Float64}, ts::Vector{Vector{Float64}})
    cells = plate(ts, Ref(ks)) do t, factors
        sites = plate(factors) do k
            (k .* t, k)
        end
        (row, factor) = sites[2]
        factor * sum(row)
    end
    total = sum(cells)
    return total
end

@testset "A nested plate stacks the rows that its cells compute" begin
    have, ks = (:ks, :ts), [0.5, -2.0]
    total(f, ts) = sum(f, ts; init = 0.0)
    for (kernel, gradient) in (
            (jax_rows_of_sites, ts -> [total(sum, ts), 2ks[2] * total(t -> sum(abs2, t), ts)]),
            (jax_records_of_sites, ts -> [0.0, 2ks[2] * total(sum, ts)]))
        native = prepare(kernel; have, want = :total)
        src = jax_source(kernel; have, want = :total, data = (:ts,), plate_layout = :chains)
        if rk_jax_available()
            for ts in ([[1.0, 2.0, 3.0], [4.0, 5.0]], [Float64[], [1.5, 4.0], [-2.0]],
                       [[0.4, 1.0], [-0.2, 0.7]], [Float64[], Float64[]])
                r = rk_jax_evaluate(src, "kernel", (ks, ts); prepare = :arguments, grad = true)
                @test r.value ≈ native(ks, ts)
                @test r.grad ≈ gradient(ts)
            end
        end
    end
end

@kernel function jax_broadcast_rows(a::Float64, left::Vector{Vector{Float64}}, right::Vector{Vector{Float64}})
    terms = plate(left, right, Ref(a)) do l, r, scale
        values = plate(l, r, Ref(scale)) do i, j, x
            x*i + j
        end
        sum(values)
    end
    total = sum(terms)
    return total
end

@testset "Packed plates broadcast singleton subjects and actual row lengths" begin
    have = (:a, :left, :right)
    src = jax_source(jax_broadcast_rows; have, want = :total, data = (:left, :right), plate_layout = :chains)
    native = prepare(jax_broadcast_rows; have, want = :total)
    if rk_jax_available()
        for (l, r) in (([[1.0], [2., 3., 4.]], [[3., 2.], [5.]]),
                       ([[1.0]], [[3., 2.], [5.]]), ([[1.0], Float64[]], [Float64[], [4.]]))
            result = rk_jax_evaluate(src, "kernel", (2.0, l, r); prepare = :arguments, grad = true)
            @test result.value == native(2.0, l, r)
            @test result.grad == native(1.0, l, r) - native(0.0, l, r)
        end
        @test_throws "DimensionMismatch" rk_jax_evaluate(src, "kernel",
            (2.0, [[1.0], [1., 2.]], [[2., 3.], [2., 3., 4.]]); prepare = :arguments)
    end
end

@traceable function jax_row_prefix(codes)
    indices = zeros(Int, length(codes))
    index = 0
    for i in eachindex(codes)
        index += codes[i] > 0
        indices[i] = index
    end
    indices
end

@kernel function jax_row_index_sum(a::Float64, codes::Vector{Vector{Int}})
    terms = plate(codes) do row
        indices = jax_row_prefix(row)
        a * sum(indices)
    end
    total = sum(terms)
    return total
end

@kernel function jax_row_read_history(a::Float64, events::Vector{Vector{Int}},
                                      visits::Vector{Vector{Int}})
    cells = plate(events, visits, Ref(a)) do kinds, reads, x
        history = scan(kinds, Ref(x); init = 0.0) do state, k, scale
            next = k > 0 ? state + scale * k : state - scale
            (next, (next, -2next))
        end
        values = plate(reads, Ref(history)) do index, path
            path[index][1] - path[index][2]
        end
        sum(values)
    end
    total = sum(cells)
    return total
end

@kernel function jax_scaled_rows(a::Float64, rows::Vector{Vector{Float64}})
    scaled = plate(rows, Ref(a)) do row, x
        x .* row
    end
    joined = reduce(vcat, scaled)
    total = sum(joined)
    return total
end

@kernel function jax_indexed_scale(a::Float64, subjects::Vector{Int}, counts::Vector{Vector{Int}})
    scaled = plate(subjects, Ref(counts), Ref(a)) do i, rows, scale
        scale ./ sqrt.(rows[i])
    end
    joined = reduce(vcat, scaled)
    total = sum(joined)
    return total
end

@testset "An empty selected row contributes no value or derivative" begin
    have = (:a, :subjects, :counts)
    src = jax_source(jax_indexed_scale; have, want = :total, data = (:subjects, :counts), plate_layout = :chains)
    ref = prepare(jax_indexed_scale; have, want = :total)
    if rk_jax_available()
        for rows in ([[1,4], Int[], [9]], [Int[], Int[]])
            subjects = collect(eachindex(rows))
            r = rk_jax_evaluate(src, "kernel", (2.0, subjects, rows); prepare = :arguments, grad = true)
            @test r.value ≈ ref(2.0, subjects, rows)
            @test r.grad ≈ ref(1.0, subjects, rows)
        end
        @test_throws MethodError ref(2.0, Int[], Vector{Int}[])
        @test_throws "reducing over an empty collection" rk_jax_evaluate(
            src, "kernel", (2.0, Int[], Vector{Int}[]); prepare = :arguments, grad = true)
    end
end

@kernel jax_mapped_row_reduction(m::Float64, b::Vector{Vector{Float64}}) = begin
    lp = plate(b, Ref(m)) do r, ms
        -0.5 * sum(abs2, r .- ms) - length(r)
    end
    total = sum(lp)
    return total
end

# A reduction of an elementwise map of a row reads the lazy row the map makes
# in a `:chains` cell (todo 1t6balu: `jnp.where` received an `_RKChainRow`).
@testset "A masked reduction reads a mapped chain row" begin
    have = (:m, :b)
    src = jax_source(jax_mapped_row_reduction; have, want = :total, data = (:b,), plate_layout = :chains)
    ref = prepare(jax_mapped_row_reduction; have, want = :total)
    if rk_jax_available()
        for b in ([[1.0, 2.0, 3.0], [4.0]], [[1.0, 2.0, 3.0], Float64[], [4.0]])
            r = rk_jax_evaluate(src, "kernel", (0.3, b); prepare = true, grad = true)
            @test r.value ≈ ref(0.3, b)
            # d/dm of -0.5 * sum((r .- m).^2) is the sum of the residuals.
            @test r.grad ≈ sum(sum(x .- 0.3; init = 0.0) for x in b)
        end
    end
end

@kernel function jax_subject_reads(a::Float64, events::Vector{Vector{Int}},
                                   visits::Vector{Vector{Int}})
    subjects = plate(events, visits, Ref(a)) do row, reads, scale
        history = scan(row, Ref(scale); init = 0.0) do s, k, x
            n = s + k*x
            (n, n)
        end
        values = plate(reads, Ref(history)) do j, h
            h[j]
        end
        (values, scale .* row)
    end
    observed = plate(subjects) do subject
        subject[1]
    end
    joined = reduce(vcat, observed)
    total = sum(joined)
    return total
end

@testset "A subject plate publishes record fields on separate event and observation schedules" begin
    have = (:a, :events, :visits)
    src = jax_source(jax_subject_reads; have, want = :total, data = (:events, :visits), plate_layout = :chains)
    # The readout checks its index after the scan.
    @test jax_has_checks(src) && first(jax_requirements(src)) == "jax"
    native = prepare(jax_subject_reads; have, want = :total)
    if rk_jax_available()
        for (events, visits) in (([[2,-1,3], Int[], [7]], [[3,1,3,2], Int[], [1]]),
                                 ([[9], [8,3]], [Int[], [2,1]]), ([[2,3], [7,9]], [[2], [1]]))
            r = rk_jax_evaluate(src, "kernel", (0.4, events, visits); prepare = :arguments, grad = true)
            @test r.value ≈ native(0.4, events, visits)
            @test r.grad ≈ native(1.0, events, visits)
        end
    end
end

@testset "Variable-length plate outputs retain their packed order" begin
    have = (:a, :rows)
    src = jax_source(jax_scaled_rows; have, want = :total, data = (:rows,), plate_layout = :chains)
    native = prepare(jax_scaled_rows; have, want = :total)
    @test occursin("else _rk_collect_rows(", string(src))
    if rk_jax_available()
        for rows in ([Float64[], [1.5, -2, 4], [3.0]], [[1.0], [2.0]], [Float64[], Float64[]])
            r = rk_jax_evaluate(src, "kernel", (2.0, rows); prepare = :arguments, grad = true)
            @test r.value == native(2.0, rows)
            @test r.grad == native(1.0, rows)
        end
        exposed = jax_source(jax_scaled_rows; have, want = :joined, data = (:rows,), plate_layout = :chains)
        rows = [[4.0], Float64[], [2.0, 7.0]]
        r = rk_jax_evaluate(exposed, "kernel", (3.0, rows); prepare = :arguments)
        @test r.value == [12.0, 6.0, 21.0]
    end
end

@testset "A second row table reads selected steps of the first row's history" begin
    have = (:a, :events, :visits)
    src = jax_source(jax_row_read_history; have, want = :total, data = (:events, :visits), plate_layout = :chains)
    native = prepare(jax_row_read_history; have, want = :total)
    if rk_jax_available()
        for (events, visits) in (([[2, -1, 3], Int[], [7]], [[3, 1, 3, 2], Int[], [1]]),
                                 ([Int[], Int[]], [Int[], Int[]]), ([[1,3], [2,-1]], [[2], [1]]))
            r = rk_jax_evaluate(src, "kernel", (0.3, events, visits); prepare = :arguments, grad = true)
            @test r.value ≈ native(0.3, events, visits)
            @test r.grad ≈ native(1.0, events, visits)
        end
        for (events, visits) in (([[1], [2,3]], [[2], Int[]]), ([Int[], [2]], [[1], Int[]]),
                                 ([[1], [2]], [Int[], [0]]))
            @test_throws BoundsError native(0.3, events, visits)
            @test_throws "BoundsError" rk_jax_evaluate(src, "kernel", (0.3, events, visits); prepare = :arguments)
        end
    end
end

@testset "A chain scans only real events and starts each row with its own carry" begin
    have = (:a, :labels, :visits)
    labels = [Int[], [1, -1, 1], Int[], [-1], Int[]]
    visits = [Int[], [2, 3, 5], Int[], [7], Int[]]
    emit(rows, counts) = jax_source(jax_row_trajectories; have, want = :total, plate_layout = :chains,
                                    data = (; labels = rows, visits = counts))
    source = emit(labels, visits)
    native = prepare(jax_row_trajectories; have, want = :total)
    @test occursin("= _rk_scan_events(", string(source))
    @test string(emit([repeat([1,-1], 35)], [ones(Int, 70)])) == string(source)
    @test_throws ArgumentError jax_source(jax_row_trajectories; have, want = :total, plate_layout = :unknown)
    if rk_jax_available()
        for (ks, cs) in ((labels, visits), (reverse(labels), reverse(visits)),
                         ([[1, -1], [-1, 1]], [[3, 4], [5, 6]]),
                         ([[1, -1]], [[3, 4], [5, 6]]),
                         ([Int[], Int[]], [Int[], Int[]]), (Vector{Int}[], Vector{Int}[]))
            r = rk_jax_evaluate(source, "kernel", (0.7, ks, cs); prepare = :arguments, grad = true)
            @test r.value ≈ native(0.7, ks, cs)
            @test r.grad ≈ native(1.0, ks, cs) # The authored recurrence is linear in scale.
        end
        @test_throws "DimensionMismatch" rk_jax_evaluate(source, "kernel", (0.7, labels, reverse(visits));
                                                         prepare = :arguments)
        mktempdir() do dir
            write(joinpath(dir, "model.py"), source)
            indexed = jax_source(jax_row_read_history; have = (:a, :events, :visits), want = :total,
                                 data = (:events, :visits), plate_layout = :chains)
            write(joinpath(dir, "indexed.py"), indexed)
            write(joinpath(dir, "verify.py"), raw"""
import jax
import numpy as np
import model
import indexed

def scan_lengths(jaxpr):
    for eq in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        if eq.primitive.name == "scan":
            yield eq.params["length"]
        for v in eq.params.values():
            for child in v if isinstance(v, (tuple, list)) else (v,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    yield from scan_lengths(child)

for n in (5, 23, 97):
    ks = [[], [1, -1], [1] * n, []]
    data = model.prepare_data(labels=ks, visits=ks)
    f = jax.jit(jax.vmap(jax.value_and_grad(lambda x: model.kernel(x, **data))))
    traces = list(scan_lengths(jax.make_jaxpr(f)(np.ones(7))))
    assert traces == [n + 2, n + 2], traces
    visits = [[], [2, 1, 2], [n, 1, n], []]
    inputs = indexed.prepare_data(events=ks, visits=visits)
    grad = jax.vmap(jax.value_and_grad(lambda x: indexed.kernel(x, **inputs)))
    traces = list(scan_lengths(jax.make_jaxpr(grad)(np.ones(7))))
    assert sorted(traces) == sorted([n + 2, n + 2, 6, 6]), traces
""")
            @test success(pipeline(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "verify.py"))`; dir); stdout, stderr))
        end
    else
        @test_skip false
    end
end

@testset "Fixed cell indices are prepared once in compact storage" begin
    rows = [[1, -1, 3], Int[], [4]]
    have = (:a, :codes)
    src = jax_source(jax_row_index_sum; have, want = :total, data = (; codes = rows), plate_layout = :chains)
    hot = split(string(src), "def kernel(")[end]
    @test !occursin("jax_row_prefix", hot)
    @test !occursin("prepared[\"codes\"]", hot)
    if rk_jax_available()
        native = prepare(jax_row_index_sum; have, want = :total)
        for codes in (rows, [[-3, 7], [13, -2]], [Int[], Int[]])
            r = rk_jax_evaluate(src, "kernel", (0.5, codes); prepare = :arguments, grad = true)
            @test r.value == native(0.5, codes)
            @test r.grad == native(1.0, codes)
        end
    end
end

@kernel function jax_prefixed_gather(x::Vector{Float64}, indices::Vector{Vector{Int}})
    scores = plate(indices, Ref(x)) do ids, values
        row = vcat(2, values[1], values[ids])
        length(row) + sum(row) + 3 * row[2] + 7 * last(row)
    end
    total = sum(scores)
    return total
end

@testset "Prefixing a gathered chain row preserves its length, order and gradient" begin
    have = (:x, :indices)
    src = jax_source(jax_prefixed_gather; have, functions = (; scores = :scores, total = :total),
                     data = (:indices,), plate_layout = :chains)
    # The packed helpers include a collector that this gather never calls.
    @test first(jax_requirements(src)) == "jax"
    if rk_jax_available()
        native = prepare(jax_prefixed_gather; have, want = :total)
        native_scores = prepare(jax_prefixed_gather; have, want = :scores)
        x = [-1.5, 2.0, 5.5]
        for rows in ([[3, 3, 1], Int[], [2]], [[3], [1]], [Int[], Int[]])
            @test rk_jax_evaluate(src, "scores", (x, rows); prepare = :arguments).value == native_scores(x, rows)
            r = rk_jax_evaluate(src, "total", (x, rows); prepare = :arguments, grad = :joint)
            @test r.joint_value == native(x, rows)
            # The score is affine in x. A unit change gives the exact partial.
            @test r.grad == [native(x .+ (eachindex(x) .== i), rows) - r.joint_value for i in eachindex(x)]
        end
        bad = [[3, 3], Int[], [4]]
        @test_throws BoundsError native(x, bad)
        @test_throws "BoundsError" rk_jax_evaluate(src, "total", (x, bad); prepare = :arguments)
        mktempdir() do dir
            path = joinpath(dir, "module.py")
            write(path, src)
            @test rk_jax_passes(`$(joinpath(@__DIR__, "jax_chain_gathers.py")) $path`)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@traceable function jax_checked_event_weight(weights, x)
    size(weights, 1) == 2 || throw(DimensionMismatch("two weight rows required"))
    weights[1, 1] * x
end

@kernel function jax_subject_weighted_history(gain::Float64, weights::Matrix{Float64},
                        samples::Vector{Vector{Float64}}, indices::Vector{Vector{Int}},
                        visits::Vector{Vector{Int}}, kinds::Vector{Vector{Int}})
    results = plate(samples, indices, visits, kinds, Ref(weights), Ref(gain)) do events, steps, obs, flags, w, a
        entries = plate(events, Ref(w), Ref(a)) do x, t, g
            jax_checked_event_weight(t, g * x)
        end
        history = scan(steps, Ref(entries); init = 0.0) do carry, i, row
            n = carry + row[i]
            (n, (n, -n))
        end
        readings = plate(obs, flags, Ref(history)) do j, flag, states
            j == -99 ? error("observation failed") : flag == 1 && j > 0 ? states[j][1] : 0.0
        end
        (readings, entries)
    end
    scores = plate(results) do subject
        sum(subject[1]) + sum(subject[2])
    end
    total = sum(scores)
    return total
end

@testset "A checked scan inside a subject checkpoint needs the JAX gradient fix" begin
    have = (:gain, :weights, :samples, :indices, :visits, :kinds)
    emit_checks(; kw...) = jax_source(jax_subject_weighted_history; have, want = :total,
                                     data = Base.tail(have), plate_layout = :chains, kw...)
    fork = ReactiveKernels._JAX_FORK
    marker = ReactiveKernels._JAX_CHECKED_SCAN
    guard = ReactiveKernels._JAX_CHECKIFY_GUARD
    src = emit_checks()
    @test occursin(marker, src.text) && !occursin(guard, src.text)
    @test jax_requirements(src) == [fork, "numpy", "scipy", "equinox"]
    for mode in (:checkify, :nan, :debug_check)
        other = emit_checks(; runtime_checks = mode, (mode === :nan ? (; rejecting = (:kernel,)) : (;))...)
        @test !occursin(marker, other.text)
        @test occursin(guard, other.text) == (mode !== :debug_check)
        @test first(jax_requirements(other)) == (mode === :debug_check ? "jax" : fork)
    end

    # A saved module has the same local calls, even with other authored names.
    saved = replace(src.text, marker * "\n" => "", "results_cell" => "worker", "history_step" => "advance_one")
    @test jax_requirements(JAXSource(saved, src.functions)) == jax_requirements(src)

    # Reusing local names must not join an unchecked scan in a collected
    # cell to a checked step in a different function. The report checks
    # only a layout after all subjects have run.
    helpers = """
    def _rk_collect_rows(cell, args, report):
        return jax.checkpoint(run_subject)(cell, args)
    def _rk_check(valid, message):
        jax.debug.callback(check, report)
    """
    collected = """
    def collect(xs):
        def cell(x):
            def step(i, y):
                return i + y
            return _rk_local_scan(step, 0, x)
        return _rk_collect_rows(cell, xs, report=lambda ok: _rk_check(ok, "layout"))
    """
    separate = """
    def other(xs):
        def cell(x):
            def step(i, y):
                _rk_check(y > 0, "positive")
                return i + y
            return _rk_local_scan(step, 0, x)
        return cell(xs)
    """
    for body in (collected, separate * collected, collected * separate)
        @test first(jax_requirements(JAXSource(helpers * body, JAXFunction[]))) == "jax"
    end
end

@testset "A checked subject table, scan and readout keep Julia's failure order" begin
    have = (:gain, :weights, :samples, :indices, :visits, :kinds)
    native = prepare(jax_subject_weighted_history; have, want = :total)
    src = jax_source(jax_subject_weighted_history; have, want = :total, data = Base.tail(have),
                     plate_layout = :chains)
    if rk_jax_available()
        w = reshape([2.0, 1.0], 2, 1)
        args = (w, [[1.0, 2.0], Float64[], [3.0]], [[2, 1], Int[], [1]], [[2, 2, 0], [-7], [1]], [[1], [0], [1]])
        r = rk_jax_evaluate(src, "kernel", (0.5, args...); prepare = :arguments, grad = true)
        @test r.value == native(0.5, args...)
        @test r.grad == native(1.0, args...)
        for (steps, obs, kind, emitted) in (([[1], [2]], [[-99], [1]], ErrorException, "error threw"),
                                             ([[2], [1]], [[1], [-99]], BoundsError, "BoundsError"))
            bad = (0.5, w, [[1.0], [2.0]], steps, obs, [[1], [1]])
            @test_throws kind native(bad...)
            @test_throws emitted rk_jax_evaluate(src, "kernel", bad; prepare = :arguments)
        end
        # The second subject's incompatible observation axes must not mask
        # a failure in the first subject's readout.
        competing = (0.5, w, [[1.0], [2.0]], [[1], [1]], [[-99], [1, 1]], [[1], [1, 1, 1]])
        @test_throws ErrorException native(competing...)
        @test_throws "error threw" rk_jax_evaluate(src, "kernel", competing; prepare = :arguments)
        # Otherwise the first incompatible subject reports its own lengths.
        for mismatched in ((0.5, w, [[1.0], [2.0]], [[1], [1]], [[1], [1, 1]], [[1], [1, 1, 1]]),
                           (0.5, w, [[1.0], [2.0]], [[1], [1]], [[1, 1], [-99]], [[1, 1, 1], [1]]))
            @test_throws DimensionMismatch native(mismatched...)
            @test_throws "DimensionMismatch" rk_jax_evaluate(src, "kernel", mismatched; prepare = :arguments)
        end
        bad_shape = (0.5, zeros(3, 1), args[2:end]...)
        @test_throws DimensionMismatch native(bad_shape...)
        @test_throws "two weight rows required" rk_jax_evaluate(src, "kernel", bad_shape; prepare = :arguments)
        # With `runtime_checks = :nan` the module's own gradient works too, and a wrong index is NaN.
        nan = jax_source(jax_subject_weighted_history; have, want = :total, data = Base.tail(have),
                         plate_layout = :chains, runtime_checks = :nan, rejecting = (:kernel,))
        @test occursin("return _rk_status_chains(", nan.text)
        mktempdir() do dir
            write(joinpath(dir, "history.py"), nan)
            write(joinpath(dir, "good.py"), _rk_jax_args(Any[0.5, args...], nan))
            write(joinpath(dir, "bad.py"), _rk_jax_args(Any[0.5, w, [[1.0], [2.0]], [[2], [1]], [[1], [1]], [[1], [1]]], nan))
            write(joinpath(dir, "driver.py"), raw"""
            import sys
            sys.path.insert(0, sys.argv[1])
            import history, numpy as np, jax.numpy as jnp
            def bound(name):
                scope = {"np": np}
                exec(open(f"{sys.argv[1]}/{name}.py").read(), scope)
                prepared = history.prepare_data(**scope["raw_data"](scope["ARGS"][1:]))
                return history.bind_gradient(history.kernel, prepared)(jnp.array([0.5, 1.0]))
            half, whole = map(float, sys.argv[2:])
            np.testing.assert_allclose(bound("good"), ([half, whole], [whole, whole]))
            assert np.isnan(bound("bad")[0]).all()
            """)
            @test rk_jax_passes(`$(joinpath(dir, "driver.py")) $dir $(native(0.5, args...)) $(native(1.0, args...))`)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@testset "Subject broadcasts use row lengths rather than storage capacities" begin
    have = (:gain, :weights, :samples, :indices, :visits, :kinds)
    native = prepare(jax_subject_weighted_history; have, want = :total)
    emit(data) = jax_source(jax_subject_weighted_history; have, want = :total,
                            data, plate_layout = :chains)
    src = emit(Base.tail(have))
    if rk_jax_available()
        w = reshape([2.0, 1.0], 2, 1)
        # Each subject has a singleton operand, although the two stored
        # maximum widths do not broadcast. Grow both widths and subject count
        # without specializing the emitted program to these data lengths.
        for (n, m, copies) in ((2, 3, 1), (7, 11, 3))
            samples = repeat([[1.0], [2.0]], copies)
            indices = repeat([[1], [1]], copies)
            for (visits, kinds) in (([ones(Int, n), [1]], [[1], ones(Int, m)]),
                                     ([[1], ones(Int, m)], [ones(Int, n), [1]]),
                                     ([Int[], ones(Int, n)], [[1], [1]]),
                                     ([Int[], Int[]], [[1], [1]]))
                visits, kinds = repeat(visits, copies), repeat(kinds, copies)
                data = (; weights = w, samples, indices, visits, kinds)
                @test string(emit(data)) == string(src)
                r = rk_jax_evaluate(src, "kernel", (0.5, values(data)...);
                                    prepare = :arguments, grad = true)
                @test r.value == native(0.5, values(data)...)
                # The entire authored model is linear in gain.
                @test r.grad == native(1.0, values(data)...)
            end
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
