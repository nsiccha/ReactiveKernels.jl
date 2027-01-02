module JAXRepeatedRowsTests
using ReactiveKernels, Test
include("jax_python.jl")

# A plate argument with one entry repeats over the cells of the others (todo
# jax-source-a-plate-13r49b4). The rows it gives the cells are then as many as
# the cells: a flattening took the entries of the first cell only, and a later
# plate mapped one row length beside several rows.
const Rows = Vector{Vector{Float64}}
const V = Vector{Float64}
@kernel repeated_flat(p::V, a::Rows, b::Rows) = begin
    z = plate(a, b, Ref(p)) do x, y, t; t[1] .* x .+ y[1]; end
    f = reduce(vcat, z)
    total = sum(f .* (1:length(f)))
end
@kernel repeated_sums(p::V, a::Rows, b::Rows) = begin
    z = plate(a, b, Ref(p)) do x, y, t; t[1] .* x .+ y[1]; end
    total = sum(sum.(z)) + sum(length.(z))
end
@kernel repeated_later(p::V, a::Rows, b::Rows) = begin
    z = plate(a, b, Ref(p)) do x, y, t; t[1] .* x .+ y[1]; end
    w = plate(z, b) do u, y; sum(u .^ 2) * y[end]; end
    total = sum(w)
end
@kernel repeated_tuples(p::V, a::Rows, b::Rows) = begin
    z = plate(a, b, Ref(p)) do x, y, t; (t[1] .* x, y[1] * t[1]); end
    w = plate(z) do q; sum(q[1]) * q[2]; end
    total = sum(w)
end
@kernel repeated_joined(p::V, a::Rows, b::Rows) = begin
    z = plate(a, b, Ref(p)) do x, y, t; vcat(x, t[1] .* y); end
    f = reduce(vcat, z)
    total = sum(f .* (1:length(f)))
end
# Parameters beside the rows: `prepare_data` cannot count these cells.
@kernel repeated_weighted(p::V, a::Rows) = begin
    z = plate(a, p) do x, t; t .* x; end
    f = reduce(vcat, z)
    w = plate(z, p) do u, t; sum(u .* t); end
    total = sum(f .* (1:length(f))) + sum(sum.(z) .^ 2) + sum(w .* (1:length(w)))
end
@kernel repeated_cells(p::V, a::Rows) = begin
    z = plate(a, p) do x, t; sum(x .* t .+ t^2); end
    total = sum(z .* (1:length(z)))
end
@kernel repeated_selected(p::V, k::Vector{Int}, a::Rows) = begin
    z = plate(k, p, Ref(a)) do i, t, r; t .* r[i]; end
    f = reduce(vcat, z)
    total = sum(f .* (1:length(f)))
end
# Selecting after the plate can change the total number of entries, even if
# there are as many indices as cells. Weight by position to check row order.
@kernel selected_flat(p::V, k::Vector{Int}, a::Rows) = begin
    z = plate(a, p) do x, t; t .* x; end
    f = reduce(vcat, z[k])
    total = sum(f .* (1:length(f)))
end
@kernel selected_or_skip(p::V, k::Vector{Int}, a::Rows) = begin
    z = plate(a, p) do x, t; t .* x; end
    total = p[1] > 0 ? sum(reduce(vcat, z[k]; init = Float64[])) : p[2]
end
@kernel repeated_pairs(p::V, a::Rows, c::Rows) = begin
    z = plate(a, c, p) do x, w, t; t .* x .+ w; end
    f = reduce(vcat, z)
    total = sum(f .* (1:length(f))) + sum(sum.(z) .^ 2)
end
# Walks and nested plates over such rows, which the packed layouts run once over the
# entries of all rows.
@kernel repeated_walk(p::V, a::Rows) = begin
    z = plate(a, p) do x, t; t .* x; end
    y = plate(z, a, p) do u, x, t
        h = scan(u, x, Ref(t); init = 0.0) do s, e, g, f; n = s * f + e * g; (n, n); end
        h
    end
    w = plate(y, z) do u, x; v = plate(u, x) do e, i; e * i; end; sum(v); end
    f = reduce(vcat, y)
    total = sum(w .* (1:length(w))) + sum(f .* (1:length(f)))
end
@kernel repeated_steps(p::V, a::Rows) = begin
    z = plate(a, p) do x, t; t .* x; end
    w = plate(z, a, p) do u, x, t
        h = scan(u, Ref(t); init = 1.0) do s, e, f; n = s * f + e; (n, n); end
        v = plate(h, x) do e, i; (e - i)^2; end
        sum(v)
    end
    total = sum(w .* (1:length(w)))
end
@kernel repeated_nested(p::V, a::Rows) = begin
    z = plate(a, p) do x, t; t .* x; end
    y = plate(z, p) do u, t; plate(u, Ref(t)) do e, f; e * f + e; end; end
    w = plate(y, a, p) do u, x, t
        v = plate(u, x, Ref(t)) do e, i, f; (e * f)^2 + i; end
        sum(v)
    end
    total = sum(w .* (1:length(w)))
end
# Such rows beside a prepared row for every cell. A packed layout read the entries of the
# first cell in all of them: it took the positions in the one prepared row.
@kernel repeated_beside(p::V, a::Rows, y::Rows) = begin
    z = plate(a, p) do x, t; t .* x; end
    w = plate(y, z, p) do o, u, t
        v = plate(o, u, Ref(t)) do e, m, f; e * exp(-m^2) * f + m; end
        sum(v)
    end
    total = sum(w .* (1:length(w)))
end
# The one prepared row itself beside full rows, which no plate has repeated.
@kernel prepared_beside(p::V, a::Rows, y::Rows) = begin
    w = plate(y, a, p) do o, u, t
        v = plate(o, u, Ref(t)) do e, m, f; e * exp(-m^2) * f + m; end
        sum(v)
    end
    total = sum(w .* (1:length(w)))
end
# One selected row beside several parameters, and rows selected among repeated ones.
@kernel repeated_taken(p::V, k::Vector{Int}, a::Rows) = begin
    z = plate(a, Ref(p)) do x, t; t[1] .* x; end
    s = z[k]
    w = plate(s, p) do u, t; v = plate(u, Ref(t)) do e, f; (e * f)^2 + e; end; sum(v); end
    total = sum(w .* (1:length(w)))
end
@kernel taken_repeated(p::V, k::Vector{Int}, a::Rows) = begin
    z = plate(a, p) do x, t; t .* x; end
    s = z[k]
    w = plate(s, Ref(p)) do u, t; v = plate(u, Ref(t[1])) do e, f; (e * f)^2 + e; end; sum(v); end
    total = sum(w .* (1:length(w)))
end
@kernel repeated_read(p::V, k::Int, a::Rows) = begin
    z = plate(a, p) do x, t; t .* x; end
    total = sum(z[k] .^ 2) * length(z)
end
# Only one entry repeats: other counts that differ are an error in Julia.
@kernel unequal_counts(p::V, a::Rows) = begin
    w = plate(a, p) do x, t; v = plate(x, Ref(t)) do e, f; (e * f)^2 + e; end; sum(v); end
    total = sum(w)
end

const ONE, THREE, GAP = [[1.0, 2.0]], [[0.5], [0.6, 0.7], [0.2, 0.1, -0.3, 0.4]], [[0.5], Float64[], [0.2, 0.1, -0.3, 0.4]]
const S1, P3 = [0.7], [0.7, -0.4, 1.3]
const LAYOUTS = (:padded, :groups, :chains, :rounds)
const CASES = NamedTuple[]
for kernel in (repeated_flat, repeated_sums, repeated_later, repeated_tuples, repeated_joined),
    (a, b) in ((ONE, THREE), (THREE, ONE), (THREE, THREE), (ONE, Rows()))
    push!(CASES, (; kernel, have = (:p, :a, :b), args = (S1, a, b)))
end
for kernel in (repeated_weighted, repeated_cells), (p, a) in ((P3, ONE), (S1, THREE), (P3, THREE), (P3, GAP), (P3, [Float64[]]))
    push!(CASES, (; kernel, have = (:p, :a), args = (p, a)))
end
for k in ([3], [3, 1, 3])
    push!(CASES, (; kernel = repeated_selected, have = (:p, :k, :a), args = (P3, k, THREE)))
end
for (a, k) in ((GAP, [2, 3, 3]), (GAP, [1, 1]), (GAP, [3, 1, 2]), (GAP, [2]),
               (ONE, [3, 1]), ([Float64[]], [2, 1, 3]))
    push!(CASES, (; kernel = selected_flat, have = (:p, :k, :a), args = (P3, k, a), layouts = LAYOUTS))
end
for k in ([0], [1, 4], Int[])
    raises = isempty(k) ? "empty collection" => "empty collection" : BoundsError => "BoundsError"
    push!(CASES, (; kernel = selected_flat, have = (:p, :k, :a), args = (P3, k, GAP), layouts = LAYOUTS, raises))
end
for (p, k) in ((P3, Int[]), (P3, [3, 1]), (-P3, [4]))
    push!(CASES, (; kernel = selected_or_skip, have = (:p, :k, :a), args = (p, k, GAP), layouts = LAYOUTS))
end
push!(CASES, (; kernel = selected_or_skip, have = (:p, :k, :a), args = (P3, [4], GAP),
                layouts = LAYOUTS, raises = BoundsError => "BoundsError"))
for (a, c) in ((ONE, [[0.3, 0.1]]), (THREE, [[0.3], [0.1, 0.2], [0.5]]))
    push!(CASES, (; kernel = repeated_pairs, have = (:p, :a, :c), args = (P3, a, c)))
end
for kernel in (repeated_walk, repeated_steps, repeated_nested), (p, a) in ((P3, ONE), (S1, THREE), (P3, GAP), (P3, [Float64[]]), (V(), ONE))
    isempty(p) && kernel === repeated_walk || push!(CASES, (; kernel, have = (:p, :a), args = (p, a), layouts = LAYOUTS))
end
for (kernel, k, a) in ((repeated_taken, [3], THREE), (repeated_taken, [3, 1, 3], THREE), (taken_repeated, [3, 1], ONE), (taken_repeated, [3, 1], THREE))
    push!(CASES, (; kernel, have = (:p, :k, :a), args = (P3, k, a), layouts = LAYOUTS))
end
for kernel in (repeated_beside, prepared_beside),
    (a, y) in ((ONE, [[1.0, 2.0], [0.3, -0.5], [0.6, 0.7]]), ([[0.4]], THREE), ([[0.4]], GAP), (THREE, THREE))
    push!(CASES, (; kernel, have = (:p, :a, :y), args = (P3, a, y), layouts = LAYOUTS))
end
# An index past the rows that the plate gives, and not past the prepared ones.
push!(CASES, (; kernel = repeated_read, have = (:p, :k, :a), args = (P3, 3, ONE), layouts = LAYOUTS))
for (kernel, p, k) in ((repeated_read, P3, 4), (repeated_taken, S1, [3]), (taken_repeated, S1, [3]), (taken_repeated, P3, [4]))
    push!(CASES, (; kernel, have = (:p, :k, :a), args = (p, k, ONE), layouts = LAYOUTS, raises = BoundsError => "BoundsError"))
end
# The padded layout gave a number for more entries than rows, and `NaN` for fewer.
for (p, a) in ((P3, THREE[1:2]), (P3[1:2], THREE))
    push!(CASES, (; kernel = unequal_counts, have = (:p, :a), args = (p, a), layouts = LAYOUTS, raises = DimensionMismatch => "broadcast"))
end

@testset "jax_source: rows of a plate argument with one entry" begin
    # Rows that a plate could repeat keep their packed form.
    for (kernel, helper) in ((repeated_walk, "_rk_scan_events"), (repeated_steps, "_rk_scan_events"), (repeated_nested, "_rk_map_rows"))
        src = string(jax_source(kernel; have = (:p, :a), want = :total, data = (:a,), plate_layout = :chains))
        calls(name) = occursin(Regex("(?<!def )$name\\("), src)
        @test calls(helper) && !calls("_rk_serial_map")
    end
    if !rk_jax_available()
        @test_skip false
    else
        runs = [(; c, layout, src = jax_source(c.kernel; c.have, want = :total, data = Base.tail(c.have), plate_layout = layout))
                for c in CASES for layout in get(c, :layouts, LAYOUTS[1:3])]
        got = rk_jax_evaluate_cases([(; r.src, r.c.args, grad = true, prepare = true) for r in runs])
        @testset "$(r.c.kernel), $(r.c.args), $(r.layout)" for (r, g) in zip(runs, got)
            native = prepare(r.c.kernel; r.c.have, want = :total)
            if haskey(r.c, :raises)
                @test_throws first(r.c.raises) native(r.c.args...)
                @test occursin(last(r.c.raises), get(g, :error, ""))
                continue
            end
            if isempty(last(r.c.args)) && r.c.kernel in (repeated_flat, repeated_joined)
                # Julia does not reduce over no cells, and neither does the module.
                @test_throws "empty collection" native(r.c.args...)
                @test occursin("empty collection", get(g, :error, ""))
                continue
            end
            @test haskey(g, :value) && isapprox(g.value, native(r.c.args...); rtol = 1e-12)
            @test haskey(g, :grad) && isapprox(collect(g.grad),
                rk_fd_gradient(v -> native(v, Base.tail(r.c.args)...), r.c.args[1]); rtol = 1e-6, atol = 1e-8)
        end

        # The program of value and gradient does not grow with the cells or the rows.
        mktempdir() do dir
            for (k, kernel) in enumerate((repeated_flat, repeated_later, repeated_joined, repeated_walk,
                                          repeated_steps, repeated_nested, selected_flat)),
                layout in LAYOUTS
                have = kernel === selected_flat ? (:p, :k, :a) : k > 3 ? (:p, :a) : (:p, :a, :b)
                write(joinpath(dir, "m$(k)_$layout.py"), jax_source(kernel; have, want = :total,
                                                                    data = Base.tail(have), plate_layout = layout))
            end
            program = """
                import sys
                sys.path.insert(0, $(_rk_py(dir)))
                import importlib, jax, numpy as np
                def programs(v):
                    v = getattr(v, "jaxpr", v)
                    return [v] if hasattr(v, "eqns") else sum(map(programs, v), []) if isinstance(v, (tuple, list)) else []
                def equations(program):
                    return sum(1 + sum(equations(p) for v in e.params.values() for p in programs(v)) for e in program.eqns)
                def size(name, one, cells, width):
                    m = importlib.import_module(name)
                    few, many = [np.arange(1.0, width + 1)], [np.arange(1.0, k % width + 2) for k in range(cells)]
                    p = np.array([0.7])
                    if name < "m4":
                        data = m.prepare_data(a=few if one else many, b=many if one else few)
                    elif name.startswith("m7_"):
                        data = m.prepare_data(a=many, k=np.arange(cells, 0, -1) if one else np.full(cells, 2))
                    else:
                        p = np.linspace(0.1, 0.9, cells) if one else p
                        data = m.prepare_data(a=few if one else many)
                    f = jax.value_and_grad(lambda p: m.kernel(p, **data))
                    return equations(jax.make_jaxpr(f)(p).jaxpr)
                for k in range(1, 8):
                    for layout in $(_rk_py(collect(string.(LAYOUTS)))):
                        for one in (True, False):
                            counts = [size(f"m{k}_{layout}", one, *shape) for shape in ((4, 3), (60, 9))]
                            assert counts[0] == counts[1], (k, layout, one, counts)
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end
end
