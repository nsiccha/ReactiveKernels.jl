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
@kernel repeated_pairs(p::V, a::Rows, c::Rows) = begin
    z = plate(a, c, p) do x, w, t; t .* x .+ w; end
    f = reduce(vcat, z)
    total = sum(f .* (1:length(f))) + sum(sum.(z) .^ 2)
end

const ONE, THREE, GAP = [[1.0, 2.0]], [[0.5], [0.6, 0.7], [0.2, 0.1, -0.3, 0.4]], [[0.5], Float64[], [0.2, 0.1, -0.3, 0.4]]
const S1, P3 = [0.7], [0.7, -0.4, 1.3]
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
for (a, c) in ((ONE, [[0.3, 0.1]]), (THREE, [[0.3], [0.1, 0.2], [0.5]]))
    push!(CASES, (; kernel = repeated_pairs, have = (:p, :a, :c), args = (P3, a, c)))
end

@testset "jax_source: rows of a plate argument with one entry" begin
    if !rk_jax_available()
        @test_skip false
    else
        runs = [(; c, layout, src = jax_source(c.kernel; c.have, want = :total, data = Base.tail(c.have), plate_layout = layout))
                for c in CASES for layout in (:padded, :groups, :chains)]
        got = rk_jax_evaluate_cases([(; r.src, r.c.args, grad = true, prepare = true) for r in runs])
        @testset "$(r.c.kernel), $(length.(r.c.args)), $(r.layout)" for (r, g) in zip(runs, got)
            native = prepare(r.c.kernel; r.c.have, want = :total)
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
            for (k, kernel) in enumerate((repeated_flat, repeated_later, repeated_joined)), layout in (:padded, :groups, :chains)
                write(joinpath(dir, "m$(k)_$layout.py"), jax_source(kernel; have = (:p, :a, :b), want = :total,
                                                                    data = (:a, :b), plate_layout = layout))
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
                    data = m.prepare_data(a=few if one else many, b=many if one else few)
                    f = jax.value_and_grad(lambda p: m.kernel(p, **data))
                    return equations(jax.make_jaxpr(f)(np.array([0.7])).jaxpr)
                for k in (1, 2, 3):
                    for layout in ("padded", "groups", "chains"):
                        for one in (True, False):
                            counts = [size(f"m{k}_{layout}", one, *shape) for shape in ((4, 3), (60, 9))]
                            assert counts[0] == counts[1], (k, layout, one, counts)
                """
            @test success(pipeline(`$RK_JAX_PYTHON -c $program`; stdout, stderr))
        end
    end
end
end
