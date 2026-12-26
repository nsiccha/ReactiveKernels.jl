using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

@kernel jax_scan_plate_reads(a::Float64, labels::Vector{Vector{Int}},
                             visits::Vector{Vector{Int}}) = begin
    totals = plate(labels, visits) do keys, order
        weights = [a, -2a]
        entries = plate(keys, Ref(weights)) do key, w
            (w[key] + a, w[key] - a)
        end
        path = scan(keys, order, Ref(entries); init = 0.0) do state, key, index, table
            next = if key == 1
                state + table[index][1]
            else
                state - table[index][2]
            end
            (next, next)
        end
        sum(path)
    end
    total = sum(totals)
    total
end

@traceable function jax_checked_entry(a, x)
    x > 0 || throw(ArgumentError("table entry must be positive"))
    a * x
end

@kernel jax_scan_checked_table(a::Float64, xs::Vector{Float64}, visits::Vector{Int}) = begin
    entries = plate(xs) do x
        jax_checked_entry(a, x)
    end
    path = scan(xs, visits, Ref(entries); init = 0.0) do acc, x, j, table
        next = acc + table[j]
        (next, next)
    end
    total = sum(path)
    total
end

@kernel jax_scan_partitioned_table(a::Float64, keys::Vector{Int}, visits::Vector{Int}) = begin
    entries = plate(keys) do k
        k == 1 ? a : -2a
    end
    path = scan(keys, visits, Ref(entries); init = 0.0) do acc, k, j, table
        next = acc + table[j]
        (next, next)
    end
    total = sum(path)
    total
end

@traceable jax_scan_score(row, state) = row[1] * state + row[2] - row[1]

@kernel jax_scan_checked_step(a::Float64, keys::Vector{Float64}, order::Vector{Int}) = begin
    entries = plate(keys) do key
        (key, a * key)
    end
    path = scan(order, Ref(entries); init = 0.0) do state, index, rows
        row = rows[index]
        next = state + jax_checked_entry(row[2], row[1])
        (next, next)
    end
    total = sum(path)
    total
end

@kernel jax_scan_record_table(a::Float64, keys::Vector{Float64},
                              orders::Vector{Vector{Int}}) = begin
    entries = plate(keys) do key
        (key, a * key)
    end
    totals = plate(orders, Ref(entries)) do order, table
        path = scan(order, Ref(table); init = 0.0) do state, index, rows
            # A carry-dependent guard keeps the row read inside the scan.
            next = if index > 0 && isfinite(state)
                jax_scan_score(rows[index], state)
            else
                state - a
            end
            (next, next)
        end
        sum(path)
    end
    total = sum(totals)
    total
end

@traceable jax_scan_move(p, state, x) = p[1] * state + p[2] * x + p[3]

# A walk over events that reads, at each event, one row of a table computed
# once per distinct interval: the table is shorter than the walk.
@kernel jax_scan_walk_tables(a::Float64, dts::Vector{Vector{Float64}}, steps::Vector{Vector{Int}},
                             amounts::Vector{Vector{Float64}}) = begin
    totals = plate(dts, steps, amounts) do dt, ks, xs
        propagators = plate(dt) do d
            (exp(-a * d), a * d, d * d)
        end
        path = scan(ks, xs, Ref(propagators); init = 0.0) do state, k, x, table
            next = jax_scan_move(table[k], state, x)
            (next, next)
        end
        sum(path)
    end
    total = sum(totals)
    total
end

@kernel jax_scan_walk_table(a::Float64, dt::Vector{Float64}, ks::Vector{Int}, xs::Vector{Float64}) = begin
    propagators = plate(dt) do d
        (exp(-a * d), a * d, d * d)
    end
    path = scan(ks, xs, Ref(propagators); init = 0.0) do state, k, x, table
        next = jax_scan_move(table[k], state, x)
        (next, next)
    end
    total = sum(path)
    total
end

@testset "A scan step reads one stacked row of a record table" begin
    # Snag traced-one-batch-bd4eb2bf: read column by column, each field had a
    # gather and a reverse scatter of its own in every round.
    have = (:a, :dts, :steps, :amounts)
    native = prepare(jax_scan_walk_tables; have, want = :total)
    src = jax_source(jax_scan_walk_tables; have, want = :total, data = (:dts, :steps, :amounts))
    flat_have = (:a, :dt, :ks, :xs)
    flat_native = prepare(jax_scan_walk_table; have = flat_have, want = :total)
    flat = jax_source(jax_scan_walk_table; have = flat_have, want = :total)
    for text in (string(src), string(flat))
        stacked, step = split(text, "def path_step("; limit = 2)
        @test occursin(r"table_rows = _rk_pack_record\(propagators\)\n\s*@_rk_table_scan_step\n\s*$", stacked)
        @test occursin(r"= _rk_stacked_row\(table_rows, k - 1\)", step)
        @test !occursin("propagators[", text)
    end
    slope(f, a) = (f(a + 1e-6) - f(a - 1e-6)) / 2e-6
    if rk_jax_available()
        # Repeated rows, a subject with one interval, and one with no events.
        for (dts, steps, amounts) in (([[0.1, 0.5, 0.25], [0.3], Float64[]], [[3, 1, 3, 2], [1, 1], Int[]],
                                       [[1.0, 0.5, -2.0, 0.25], [2.0, 1.0], Float64[]]),
                                      ([[0.2, 0.4]], [[2, 2, 1, 2, 1]], [[0.5, 1.5, -1.0, 2.0, 0.25]]),
                                      ([Float64[]], [Int[]], [Float64[]]))
            r = rk_jax_evaluate(src, "kernel", (0.75, dts, steps, amounts); prepare = :arguments, grad = true)
            @test r.value ≈ native(0.75, dts, steps, amounts)
            @test r.grad ≈ slope(a -> native(a, dts, steps, amounts), 0.75) rtol = 1e-6 atol = 1e-9
        end
        args = ([0.1, 0.5, 0.25], [3, 1, 3, 2], [1.0, 0.5, -2.0, 0.25])
        r = rk_jax_evaluate(flat, "kernel", (0.75, args...); grad = true)
        @test r.value ≈ flat_native(0.75, args...)
        @test only(r.grad) ≈ slope(a -> flat_native(a, args...), 0.75) rtol = 1e-6
        mktempdir() do dir
            write(joinpath(dir, "model.py"), src)
            write(joinpath(dir, "trace.py"), raw"""
import jax
import numpy as np
import model

def scatters(jaxpr, in_scan=False):
    for eq in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        if in_scan and eq.primitive.name == "scatter-add":
            yield eq.invars[0].aval.shape
        for param in eq.params.values():
            for child in param if isinstance(param, (tuple, list)) else (param,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    yield from scatters(child, in_scan or eq.primitive.name == "scan")

# Three subjects with four intervals each and seven events: each round of the
# reverse walk adds one row of three adjacent fields to one table.
data = model.prepare_data(dts=[np.linspace(0.1, 0.4, 4)] * 3, steps=[np.array([1, 4, 2, 2, 3, 1, 4])] * 3,
                          amounts=[np.linspace(-1.0, 1.0, 7)] * 3)
shapes = list(scatters(jax.make_jaxpr(jax.grad(lambda a: model.kernel(a, **data)))(0.75)))
assert shapes == [(3, 4, 3)], shapes
""")
            @test success(pipeline(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "trace.py"))`; dir); stdout, stderr))
        end
    end
end

@testset "Ordinary JAX reverse of a scan over a shared record table" begin
    checked = jax_source(jax_scan_checked_step; have = (:a, :keys, :order), want = :total)
    @test !occursin("@_rk_table_scan_step", string(checked))
    have = (:a, :keys, :orders)
    native = prepare(jax_scan_record_table; have, want = :total)
    src = jax_source(jax_scan_record_table; have, want = :total, data = (:keys, :orders))
    @test occursin("@_rk_table_scan_step", string(src))
    @test occursin(r"record_entry\w* = _rk_stacked_row\(table_rows, ", string(src))
    if rk_jax_available()
        for orders in ([[1, 0, 2, 1], [2], Int[]], [zeros(Int, 9)], [Int[]], Vector{Int}[])
            keys = [0.25, -0.5]
            r = rk_jax_evaluate(src, "kernel", (0.6, keys, orders); prepare = :arguments, grad = true)
            @test r.value ≈ native(0.6, keys, orders)
            # The recurrence is affine in a, including its inactive arm.
            @test r.grad ≈ native(1.0, keys, orders) - native(0.0, keys, orders)
        end
        mktempdir() do dir
            write(joinpath(dir, "model.py"), src)
            write(joinpath(dir, "trace.py"), raw"""
import jax
import jax.numpy as jnp
import numpy as np
import model

# A scalar consumer of one field should allow JAX to prune the other input
# columns. Packing the rows first makes all five columns live in this trace.
def projected(columns, indices):
    return jax.vmap(lambda i: model._rk_record_at(columns, i)[2])(indices).sum()

for n in (7, 61):
    columns = tuple(jnp.arange(n, dtype=float) + k for k in range(5))
    indices = jnp.array([0, n - 1, 0])
    value, gradient = jax.value_and_grad(projected)(columns, indices)
    np.testing.assert_equal(float(value), n + 5)
    host_columns = tuple(np.asarray(column) for column in columns)
    np.testing.assert_equal(float(jax.jit(lambda i: projected(host_columns, i))(indices)), n + 5)
    for k, column in enumerate(gradient):
        expected = np.bincount(indices, minlength=n) if k == 2 else np.zeros(n)
        np.testing.assert_array_equal(column, expected)
    ir = jax.jit(projected).lower(columns, indices).compiler_ir("stablehlo")
    main = next(f for f in ir.body.operations if f.attributes["sym_name"].value == "main")
    assert len(main.arguments) == 2  # The selected column and the index vector.

def steps(jaxpr):
    for eq in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        if eq.primitive.name == "scan" and not eq.params["reverse"]:
            yield eq
        for param in eq.params.values():
            for child in param if isinstance(param, (tuple, list)) else (param,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    yield from steps(child)

def tape(n):
    data = model.prepare_data(keys=np.linspace(0.1, 0.9, n),
                              orders=[np.arange(1, n+1), np.array([0, 1])])
    grad = jax.grad(lambda a: model.kernel(a, **data))
    scan, = (s for s in steps(jax.make_jaxpr(grad)(0.6)) if s.params["length"] == n)
    return sum(v.aval.size for v in scan.outvars)

enabled = model._rk_table_scan_step
for n in (13, 37):
    model._rk_table_scan_step = enabled
    compact = tape(n)
    model._rk_table_scan_step = lambda step: step
    ordinary = tape(n)
    assert compact < ordinary, (n, compact, ordinary)
""")
            @test success(pipeline(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "trace.py"))`; dir); stdout, stderr))
        end
    end
end

@testset "JAX scan reads one numeric plate cell at the requested index" begin
    have = (:a, :labels, :visits)
    native = prepare(jax_scan_plate_reads; have, want = :total)
    emit(labels, visits) = jax_source(jax_scan_plate_reads; have, want = :total, data = (; labels, visits))
    labels = [[1, 2, 1, 2], [2], Int[]]
    visits = [[2, 4, 2, 1], [1], Int[]]
    src = emit(labels, visits)
    # The table is computed once, as in Julia, and the scan gets the entries it asks for.
    @test occursin("_rk_scan_index(entries, ", string(src))
    chain = jax_source(jax_scan_plate_reads; have, want = :total, data = (:labels, :visits), plate_layout = :chains)
    @test occursin("= _rk_map_rows(", string(chain))
    @test occursin("= _rk_scan_events(", string(chain))
    if rk_jax_available()
        for (ks, js) in ((labels, visits), (reverse(labels), reverse(visits)),
                         ([fill(2, 17)], [collect(17:-1:1)]),
                         ([Int[], Int[]], [Int[], Int[]]), (Vector{Int}[], Vector{Int}[]))
            @test string(emit(ks, js)) == string(src)
            r = rk_jax_evaluate(src, "kernel", (0.7, ks, js); prepare = :arguments, grad = true)
            @test r.value ≈ native(0.7, ks, js)
            # Each recurrence is linear in a, so the native unit response is its derivative.
            @test r.grad ≈ native(1.0, ks, js)
            packed = rk_jax_evaluate(chain, "kernel", (0.7, ks, js); prepare = :arguments, grad = true)
            @test packed.value ≈ r.value
            @test packed.grad ≈ r.grad
        end
        mktempdir() do dir
            write(joinpath(dir, "model.py"), src)
            write(joinpath(dir, "trace.py"), raw"""
import jax
import numpy as np
import model

def equations(jaxpr):
    for eq in getattr(jaxpr, "jaxpr", jaxpr).eqns:
        yield eq
        for param in eq.params.values():
            for child in param if isinstance(param, (list, tuple)) else (param,):
                if hasattr(child, "jaxpr") or hasattr(child, "eqns"):
                    yield from equations(child)

sizes = []
for n in (7, 31, 127):
    labels = [np.resize([1, 2], n - i) for i in range(3)]
    visits = [np.arange(len(row), 0, -1) for row in labels]
    data = model.prepare_data(labels=labels, visits=visits)
    read = jax.vmap(lambda a: model.kernel(a, **data))
    eqns = list(equations(jax.make_jaxpr(read)(np.ones(5))))
    scans = [e for e in eqns if e.primitive.name == "scan"]
    # Where the shorter rows have ended, another scan goes on with fewer rows, so together
    # the scans take no more steps than the longest row.
    steps = [e.params["length"] for e in scans]
    assert 0 < sum(steps) <= n, steps
    # A table column carried into a scan would span operations, draws and rows.
    for a in (v.aval for e in scans for v in e.invars):
        assert not (np.issubdtype(a.dtype, np.floating) and set((3, 5, n)) <= set(a.shape)), a
    sizes.append(len(eqns))
assert max(sizes) <= 2 * min(sizes), sizes
""")
            @test success(pipeline(Cmd(`$RK_JAX_PYTHON $(joinpath(dir, "trace.py"))`; dir); stdout, stderr))
        end
    else
        @test_skip false
    end
end

@testset "A scan leaves checks on unvisited plate cells in force" begin
    have = (:a, :xs, :visits)
    xs, visits = [1.0, -2.0], [1, 1]
    src = jax_source(jax_scan_checked_table; have, want = :total)
    @test !occursin("plate_entry =", string(src))
    native = prepare(jax_scan_checked_table; have, want = :total)
    @test_throws ArgumentError native(0.7, xs, visits)
    if rk_jax_available()
        @test_throws "table entry must be positive" rk_jax_evaluate(src, "kernel", (0.7, xs, visits))
        r = rk_jax_evaluate(src, "kernel", (0.7, abs.(xs), visits); grad = true)
        @test r.value ≈ native(0.7, abs.(xs), visits)
        @test r.grad ≈ native(1.0, abs.(xs), visits)
    end
end

@testset "A scan indexes partitioned plate results in their original order" begin
    have = (:a, :keys, :visits)
    src = jax_source(jax_scan_partitioned_table; have, want = :total, data = (:keys, :visits))
    @test occursin("entries_lane_order", string(src))
    if rk_jax_available()
        keys, visits = [2, 1, 2, 1], [4, 2, 4, 1]
        native = prepare(jax_scan_partitioned_table; have, want = :total)
        r = rk_jax_evaluate(src, "kernel", (0.7, keys, visits); prepare = :arguments, grad = true)
        @test r.value ≈ native(0.7, keys, visits)
        @test r.grad ≈ native(1.0, keys, visits)
    end
end
