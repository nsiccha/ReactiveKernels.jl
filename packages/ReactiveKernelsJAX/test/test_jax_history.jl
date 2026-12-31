module JAXHistoryStorageTests
using ReactiveKernels, Test, DifferentiationInterface
import Enzyme
include("jax_python.jl")

@traceable function checked_scale(a)
    a > 0 || throw(ArgumentError("history_value _history_read"))
    a
end

@kernel lagged(a::Float64, x::Vector{Float64}) = begin
    ys = scan(eachindex(x); init = 0.0, history = 2.0) do carry, t, history
        previous = t > 1 ? history[t - 1] : 0.0
        (carry, checked_scale(a) * previous + x[t] + history[t])
    end
    total = sum(ys)
end

@kernel seeded(a::Float64, x::Vector{Float64}, seeds::Vector{Float64}) = begin
    m = length(seeds)
    ys = scan(eachindex(x); init = 0.0, history = seeds) do carry, t, history
        # Reading current/future cells gives zero; leading entries and
        # outputs retain their absolute, seed-prefixed positions.
        (carry, a * history[t] + x[t] + history[t + m])
    end
    total = sum(ys)
end

@kernel mixed_lags(a::Float64, x::Vector{Float64}) = begin
    ys = scan(eachindex(x); init = 0.0, history = 0.0) do carry, t, history
        previous = t <= 2 ? 0.0 : t % 2 == 0 ? history[t - 1] : history[t - 2]
        (carry, a * previous + x[t])
    end
    total = sum(ys)
end

@kernel blocks(a::Float64, x::Vector{Float64}, weights::Vector{Float64}) = begin
    K = length(weights)
    N = length(x)
    ys = scan(1:(N * K); init = 0.0, history = 0.0) do carry, cell, history
        t = (cell - 1) ÷ K + 1
        j = (cell - 1) % K + 1
        previous = t == 1 ? weights[j] :
            sum(history[(t - 2) * K + i] * weights[i] for i in 1:K; init = 0.0)
        (carry, a * previous + x[t])
    end
    total = sum(ys)
end

@kernel arbitrary(a::Float64, indices::Vector{Int}) = begin
    ys = scan(eachindex(indices); init = 0.0, history = 1.0) do carry, t, history
        (carry, a * history[indices[t]])
    end
    total = sum(ys)
end

@kernel seeded_blocks(a::Float64, x::Vector{Float64}, weights::Vector{Float64}) = begin
    K = length(weights)
    N = length(x)
    ys = scan((K + 1):(N * K); init = 0.0, history = weights) do carry, cell, history
        t = (cell - 1) ÷ K + 1
        previous = sum(history[(t - 2) * K + i] * weights[i] for i in 1:K; init = 0.0)
        (carry, a * previous + x[t])
    end
    total = sum(ys)
end

@kernel whole_history(a::Float64, x::Vector{Float64}) = begin
    ys = scan(x; init = 0.0, history = 1.0) do carry, value, history
        (carry, a * sum(history) + value)
    end
    total = sum(ys)
end

@traceable function repeat_from_index(a, n)
    total = 0.0
    for j in n:(n + 2)
        total += a * j
    end
    total
end

@kernel range_history(a::Float64, counts::UnitRange{Int}) = begin
    ys = scan(counts; init = 0.0, history = 0.0) do carry, n, history
        previous = n > 1 ? history[n - 1] : 0.0
        next = previous + repeat_from_index(a, n)
        (next, next)
    end
    total = sum(ys)
end

@testset "JAX history indices retain prepared loop bounds" begin
    have = (:a, :counts)
    src = jax_source(range_history; have, want = :total, data = (; counts = 1:4))
    @test !occursin("compact_history = False", src.text)
    native = prepare(range_history; have, want = :total)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for counts in (1:0, 1:4, 1:19)
        @test src.text == jax_source(range_history; have, want = :total, data = (; counts)).text
        if rk_jax_available()
            gradient = ad_gradient(range_history, backend, 0.4, counts; active = :a, want = :total)
            for mode in (true, :arguments)
                result = rk_jax_evaluate(src, :kernel, (0.4, counts); grad = true, prepare = mode)
                @test result.value ≈ native(0.4, counts) rtol = 1e-12 atol = 1e-12
                @test result.grad ≈ gradient rtol = 1e-12 atol = 1e-12
            end
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end

@testset "JAX history scans retain only proven bounded lag in the carry" begin
    cases = ((lagged, (:a, :x), (Float64[],)),
             (lagged, (:a, :x), ([0.2],)),
             (lagged, (:a, :x), (sin.(1:19),)),
             (mixed_lags, (:a, :x), (sin.(1:19),)),
             (seeded, (:a, :x, :seeds), (Float64[], [1.0, 2.0])),
             (seeded, (:a, :x, :seeds), (sin.(1:19), Float64[])),
             (seeded, (:a, :x, :seeds), (sin.(1:19), [1.0, 2.0])),
             (seeded, (:a, :x, :seeds), (sin.(1:19), collect(1.0:5.0))),
             (blocks, (:a, :x, :weights), (Float64[], [0.3, 0.7])),
             (blocks, (:a, :x, :weights), (sin.(1:19), [1.0])),
             (blocks, (:a, :x, :weights), (sin.(1:19), [0.3, 0.7])),
             (blocks, (:a, :x, :weights), (sin.(1:19), fill(0.2, 5))),
             (seeded_blocks, (:a, :x, :weights), (Float64[], [0.3, 0.7])),
             (seeded_blocks, (:a, :x, :weights), (sin.(1:19), [0.3, 0.7])),
             (arbitrary, (:a, :indices), ([1, 1, 2, 7, 1, 5, 3],)),
             (whole_history, (:a, :x), (sin.(1:9),)))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    a = 0.4
    for (kernel, have, data) in cases
        src = jax_source(kernel; have, want = :total)
        kernel === lagged && @test occursin("\"history_value _history_read\"", src.text)
        native = prepare(kernel; have, want = :total)
        value = native(a, data...)
        gradient = ad_gradient(kernel, backend, a, data...; active = :a, want = :total)
        if kernel === arbitrary || kernel === whole_history
            @test occursin("compact_history = False", src.text)
        else
            @test !occursin("compact_history = False", src.text)
        end
        if rk_jax_available()
            result = rk_jax_evaluate(src, :kernel, (a, data...); grad = true)
            @test result.value ≈ value rtol = 1e-12 atol = 1e-12
            @test result.grad ≈ gradient rtol = 1e-12 atol = 1e-12
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
    if rk_jax_available()
        x, initial = sin.(1:19), [1.0, 2.0, 3.0]
        src = jax_source(seeded; have = (:seeds, :a, :x), want = :total)
        result = rk_jax_evaluate(src, :kernel, (initial, a, x); grad = true)
        @test result.grad ≈ ad_gradient(seeded, backend, a, x, initial;
                                       active = :seeds, want = :total) rtol = 1e-12
    end
    # Changing data lengths or the row width never specializes the source.
    src = jax_source(blocks; want = :total, data = (; x = sin.(1:8), weights = [0.3, 0.7]))
    for (n, k) in ((0, 1), (8, 2), (128, 5))
        @test src.text == jax_source(blocks; want = :total,
                                    data = (; x = sin.(1:n), weights = fill(1.0 / k, k))).text
    end
    if rk_jax_available()
        mktempdir() do dir
            path = joinpath(dir, "blocks.py")
            write(path, src)
            program = """
                import importlib.util
                import jax, numpy as np
                spec = importlib.util.spec_from_file_location('blocks', $(_rk_py(path)))
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                sizes = []
                for n in (8, 128):
                    prepared = m.prepare_data(x=np.sin(np.arange(1, n+1)), weights=np.array([0.3, 0.7]))
                    f = lambda a: m.kernel(a, **prepared)
                    jp = jax.make_jaxpr(f)($a).jaxpr
                    scans = [e for e in jp.eqns if e.primitive.name == 'scan']
                    assert scans
                    def carry(scan):
                        if 'ft_in' in scan.params:
                            return scan.params['ft_in'].update(scan.invars).unpack()[1]
                        start = scan.params['num_consts']
                        return scan.invars[start:start+scan.params['num_carry']]
                    carried = [v for scan in scans for v in carry(scan)]
                    sizes.append(max(np.prod(v.aval.shape) for v in carried))
                # The dependency spans at most two rows less one cell.
                assert max(sizes) <= 3 and sizes[0] == sizes[1], sizes
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end

# A history scan over each ragged row of a plate. The rows are padded to the
# longest; a step past a row's own length is not one of Julia's and must not
# run: `log(d * a)` of an empty row's padding has no finite derivative.
@kernel ragged_feedback(a::Float64, rows::Vector{Vector{Float64}}) = begin
    totals = plate(rows, Ref(a)) do row, a
        ys = scan(row, eachindex(row), Ref(a); init = 0, history = 0.0) do carry, d, j, a, earlier
            c = sum((earlier[i] * a^(j - i) for i in 1:j-1); init = 0.0)
            (carry, log(d * a) * exp(-0.1 * c))
        end
        sum(ys)
    end
    total = sum(totals)
end

@kernel ragged_lagged(a::Float64, rows::Vector{Vector{Float64}}) = begin
    totals = plate(rows, Ref(a)) do row, a
        ys = scan(row, eachindex(row), Ref(a); init = 0.0, history = 2.0) do carry, d, j, a, earlier
            previous = j > 1 ? earlier[j - 1] : 0.0
            (carry + d, a * previous + log(d * a) + carry)
        end
        sum(ys)
    end
    total = sum(totals)
end

@kernel ragged_seeded(a::Float64, rows::Vector{Vector{Float64}}, seeds::Vector{Float64}) = begin
    totals = plate(rows, Ref(a), Ref(seeds)) do row, a, seeds
        ys = scan(row, eachindex(row), Ref(a); init = 0.0, history = seeds) do carry, d, j, a, earlier
            (carry, a * earlier[j] + log(d * a))
        end
        sum(ys)
    end
    total = sum(totals)
end

# The lag in earlier[j] is the number of live seeds. With none, the
# current entry is still unwritten. Both inputs contribute to the gradient.
@kernel ragged_ring(a::Float64, rows::Vector{Vector{Float64}}, seeds::Vector{Vector{Float64}}) = begin
    totals = plate(rows, seeds, Ref(a)) do row, seed, a
        leading = a .* seed
        ys = scan(row, eachindex(row), Ref(a); init = 0, history = leading) do c, d, j, a, earlier
            (c, a * earlier[j] + log(a * d))
        end
        sum(ys) + length(ys)
    end
    total = sum(totals)
end

@kernel ragged_path(a::Float64, rows::Vector{Vector{Float64}}, seeds::Vector{Vector{Float64}}) = begin
    totals = plate(rows, seeds, Ref(a)) do row, seed, a
        leading = a .* seed
        m = length(leading)
        ys = scan(row, eachindex(row), Ref(m); init = 0, history = leading) do c, d, j, m, earlier
            k = m + j
            previous = k > 1 ? earlier[k - 1] : 0.0
            # The first entry may be arbitrarily far back. The current
            # entry must read zero even when it overlaps stored seed padding.
            (c, previous * d + earlier[1] + earlier[k] + length(earlier))
        end
        # A renewal model takes just the new entries after the seeds.
        sum(ys[(m + 1):end]) + length(ys)
    end
    total = sum(totals)
end

@kernel ragged_prefix(a::Float64, x::Vector{Float64}, seeds::Vector{Vector{Float64}}) = begin
    totals = plate(seeds, Ref(x), Ref(a)) do seed, x, a
        ys = scan(x, eachindex(x), Ref(a); init = 0, history = seed) do c, d, j, a, earlier
            (c, a * earlier[j] + d)
        end
        sum(ys) + length(ys)
    end
    total = sum(totals)
end

@testset "JAX seed and step lengths vary independently in each cell" begin
    # Different longest rows, steps without seeds, seeds without steps, neither.
    rows = [[0.4, 1.5, 0.2], [1.1], [1.5, 0.7], Float64[], Float64[]]
    seeds = [[2.0], [1.0, -0.5, 0.25, 0.7], Float64[], [3.0, 0.2], Float64[]]
    a = 0.4
    empty = Vector{Float64}[]
    ragged = ((rows, seeds), ([[0.6], Float64[]], [Float64[], Float64[]]),
              ([Float64[], Float64[]], [[0.5], [1.0, 0.7]]), (empty, empty))
    for (kernel, datasets) in ((ragged_ring, ragged), (ragged_path, ragged),
                               (ragged_prefix, ((rows[1], seeds), (Float64[], seeds))))
        have = (:a, kernel === ragged_prefix ? :x : :rows, :seeds)
        data = NamedTuple{Base.tail(have)}
        native = prepare(kernel; have, want = :total)
        src = jax_source(kernel; have, want = :total)
        prepared = jax_source(kernel; have, want = :total, data = data(first(datasets)))
        @test occursin("compact_history = False", src.text) == (kernel === ragged_path)
        @test count("jax.lax.scan(", src.text) == 1
        @test occursin("jax.lax.cond(live", model_code(src)) == (kernel !== ragged_prefix)
        for (x, h) in datasets
            @test prepared.text == jax_source(kernel; have, want = :total, data = data((x, h))).text
            value = native(a, x, h)
            gradient = ad_gradient(kernel, AutoEnzyme(; mode = Enzyme.Reverse), a, x, h;
                                   active = :a, want = :total)
            @test isfinite(value) && isfinite(gradient)
            if rk_jax_available()
                for (module_src, mode) in ((src, false), (prepared, :arguments))
                    result = rk_jax_evaluate(module_src, :kernel, (a, x, h);
                                             grad = :joint, prepare = mode)
                    @test result.value ≈ value rtol = 1e-12 atol = 1e-12
                    @test result.joint_value ≈ value rtol = 1e-12 atol = 1e-12
                    @test result.grad ≈ gradient rtol = 1e-12 atol = 1e-12
                end
            else
                @test_skip "RK_JAX_PYTHON not set"
            end
        end
    end
end

@testset "JAX history scans over ragged plate rows skip the steps past each row" begin
    ragged = [[0.5, 1.5, 2.5], Float64[], [1.2], [0.7, 0.9, 1.1, 2.0, 0.3]]
    datasets = (ragged, [Float64[], Float64[]], [[0.8, 0.6]], Vector{Float64}[],
                [collect(range(0.3, 2.0; length = 23)), [1.0], Float64[]])
    seeds = [0.5, -0.25]
    cases = ((ragged_feedback, (:a, :rows), ()),
             (ragged_lagged, (:a, :rows), ()),
             (ragged_seeded, (:a, :rows, :seeds), (seeds,)),
             (ragged_seeded, (:a, :rows, :seeds), (Float64[],)))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    a = 0.4
    for (kernel, have, shared) in cases
        native = prepare(kernel; have, want = :total)
        src = jax_source(kernel; have, want = :total)
        names = Base.tail(have)
        prepared = jax_source(kernel; have, want = :total,
                              data = NamedTuple{names}((ragged, shared...)))
        # The full layout serves the generator over all earlier entries; a
        # bounded lag keeps its rolling carry.
        @test occursin("compact_history = False", src.text) == (kernel === ragged_feedback)
        # Each row's steps stay one scan whose skipped steps are a lazy branch.
        @test count("jax.lax.scan(", src.text) == 1
        @test occursin("jax.lax.cond(live", model_code(src))
        for rows in datasets
            # Row counts and lengths are data: they never specialize the source.
            @test prepared.text == jax_source(kernel; have, want = :total,
                data = NamedTuple{names}((rows, shared...))).text
            value = native(a, rows, shared...)
            gradient = ad_gradient(kernel, backend, a, rows, shared...; active = :a, want = :total)
            @test isfinite(value) && isfinite(gradient)
            if rk_jax_available()
                result = rk_jax_evaluate(src, :kernel, (a, rows, shared...); grad = true)
                @test result.value ≈ value rtol = 1e-12 atol = 1e-12
                @test result.grad ≈ gradient rtol = 1e-12 atol = 1e-12
                for mode in (true, :arguments)
                    result = rk_jax_evaluate(prepared, :kernel, (a, rows, shared...);
                                             grad = true, prepare = mode)
                    @test result.value ≈ value rtol = 1e-12 atol = 1e-12
                    @test result.grad ≈ gradient rtol = 1e-12 atol = 1e-12
                end
            else
                @test_skip "RK_JAX_PYTHON not set"
            end
        end
    end
    if rk_jax_available()
        seeded = jax_source(ragged_seeded; have = (:seeds, :a, :rows), want = :total)
        result = rk_jax_evaluate(seeded, :kernel, (seeds, a, ragged); grad = true)
        @test result.grad ≈ ad_gradient(ragged_seeded, backend, a, ragged, seeds;
                                       active = :seeds, want = :total) rtol = 1e-12
        # Longer rows and more rows trace the same program: one scan, the same
        # number of equations, in the value and in its reverse derivative.
        mktempdir() do dir
            for (name, kernel) in (("feedback", ragged_feedback), ("ring", ragged_ring),
                                   ("path", ragged_path))
                data = kernel === ragged_feedback ? (; rows = ragged) : (; rows = ragged, seeds = ragged)
                write(joinpath(dir, name * ".py"),
                      jax_source(kernel; have = (:a, keys(data)...), want = :total, data))
            end
            program = """
                import sys
                import jax, numpy as np
                sys.path.insert(0, $(_rk_py(dir)))
                import feedback, ring, path
                def count(graph, name=None):
                    graph = getattr(graph, 'jaxpr', graph)
                    total = 0
                    for e in graph.eqns:
                        total += name is None or e.primitive.name == name
                        for parameter in e.params.values():
                            children = parameter if isinstance(parameter, (tuple, list)) else (parameter,)
                            for child in children:
                                if hasattr(child, 'jaxpr') or hasattr(child, 'eqns'):
                                    total += count(child, name)
                    return total
                shapes = {m: [] for m in (feedback, ring, path)}
                # From 9 to 300 entries a row and from 5 to 40 rows. (A widest row
                # of two entries traces four fewer reverse equations: JAX
                # simplifies the one-entry sum over the earlier entries.)
                for rows in ([[0.4] * 9, [1.0], [], [2.0], [0.3, 0.2]],
                             [list(np.linspace(0.3, 2.0, 70)), [1.0], [], [0.4] * 9, [2.0]],
                             [list(np.linspace(0.3, 2.0, 300))] + [[1.0, 2.0]] * 39):
                    x = [np.asarray(r, dtype=np.float64) for r in rows]
                    for m, sizes in shapes.items():
                        data = {} if m is feedback else dict(seeds=[r[::2] for r in reversed(x)])
                        prepared = m.prepare_data(rows=x, **data)
                        f = lambda a: m.kernel(a, **prepared)
                        primal = jax.make_jaxpr(f)($a).jaxpr
                        reverse = jax.make_jaxpr(jax.grad(f))($a).jaxpr
                        sizes.append((count(primal, 'scan'), count(primal),
                                      count(reverse, 'scan'), count(reverse)))
                for m, sizes in shapes.items():
                    print(m.__name__, 'history trace (scans, equations; primal then reverse):', sizes)
                    assert sizes[0][0] == 1 and len(set(sizes)) == 1, sizes
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end
end
