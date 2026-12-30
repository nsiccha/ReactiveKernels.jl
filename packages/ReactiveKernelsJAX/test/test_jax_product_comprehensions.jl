module JAXProductComprehensionTests
# A generator over several iterators, `[f(b, j) for b in r, j in s]`, is
# Julia's product of the iterators: an array with one axis per iterator,
# entry `[b, j]` the element at both. `jax_source` used to read the first
# iterator alone, so the second was never bound and emission failed with
# "`j` is not defined" (snag jax-two-iterator-7e934a51). It is one map per
# axis, the last innermost: `jax.vmap(jax.vmap(f, in_axes=(None, 0)),
# in_axes=(0, None))(r, s)`, in comprehensions, typed comprehensions and
# reductions, over ranges and collections. A comprehension whose range ends
# at data is refused: a padded array carries one length, not one per axis.
using ReactiveKernels, Test
include("jax_python.jl")

@traceable product_rowcol(u, v) = [u[b] + v[j] for b in 1:length(u), j in 1:length(v)]
@traceable product_matrix(A, v) = [A[b, j] * v[j] for b in 1:size(A, 1), j in 1:size(A, 2)]
@kernel jax_product_vectors(u, v) = begin
    M = product_rowcol(u, v)
end
@kernel jax_product_matrix(A, v) = begin
    M = product_matrix(A, v)
end
@kernel jax_product_squares(u::Vector{Float64}, v::Vector{Float64}) = begin
    M = product_rowcol(u, v)
    total = sum(M .* M)
end
@kernel jax_product_three(u::Vector{Float64}, v::Vector{Float64}, w::Vector{Float64}) = begin
    T = [u[a] * v[b] - w[c] for a in eachindex(u), b in eachindex(v), c in eachindex(w)]
end
@kernel jax_product_collections(u::Vector{Float64}, v::Vector{Float64}) = begin
    M = Float64[i * x + y for (i, x) in enumerate(u), y in v]
end
@kernel jax_product_block(u::Vector{Float64}, v::Vector{Float64}) = begin
    M = [begin
             t = u[b] * v[j]
             t + exp(t)
         end for b in 1:length(u), j in 1:length(v)]
    total = sum(M)
end
@kernel jax_product_reductions(u::Vector{Float64}, v::Vector{Float64}) = begin
    total = sum((u[b] * v[j] + b - j for b in 1:length(u), j in 1:length(v)); init = 0.5) +
        maximum(u[b] - v[j] for b in 1:length(u), j in 1:length(v)) +
        sum(u[b] * v[j] for b in 1:length(u), j in 1:length(v) if b != j; init = 0.0)
end
# Ranges that end at a padded row's length mask their own axis; a range
# whose ends are prepared entries takes a static number of steps.
@kernel jax_product_padded(R::Vector{Vector{Float64}}, w::Vector{Float64}) = begin
    cells = plate(R) do r
        sum(r[i] * w[j] + i * j for i in 1:length(r), j in 1:length(w)) +
            sum(r[i] * r[j] for i in 1:length(r), j in 1:length(r) if i <= j; init = 0.0)
    end
    total = sum(cells)
end
@kernel jax_product_stepped(x::Vector{Float64}, starts::Vector{Int}, stops::Vector{Int}) = begin
    cells = plate(starts, stops) do a, b
        sum(log(x[t]) * (j - 1.5) for j in 1:2, t in a:b; init = 0.0)
    end
    total = sum(abs2, cells)
end
@kernel jax_product_padded_matrix(R::Vector{Vector{Float64}}, w::Vector{Float64}) = begin
    cells = plate(R) do r
        M = [r[i] * w[j] for i in 1:length(r), j in 1:length(w)]
        sum(M)
    end
    total = sum(cells)
end

const VECTORS = (have = (:u, :v), types = (; u = Vector{Float64}, v = Vector{Float64}))
# The driver returns an array as nested rows.
product_matrix_value(rows, m, n) =
    m == 0 || n == 0 ? zeros(m, n) : permutedims(reduce(hcat, [Float64.(r) for r in rows]))

@testset "jax_source: a comprehension over several iterators" begin
    vectors = plain_reads(string(jax_source(jax_product_vectors; VECTORS..., want = :M)))
    @test occursin("return jax.vmap(jax.vmap(lambda b, j: u[b - 1] + v[j - 1], in_axes=(None, 0)), " *
                   "in_axes=(0, None))(jnp.arange(1, u.size + 1), jnp.arange(1, v.size + 1))",
                   vectors)
    # No elements along either axis: zeros of the product's shape.
    @test occursin("jnp.zeros((max(u.size, 0), max(v.size, 0)), dtype=jnp.float64)", vectors)
    matrix = plain_reads(string(jax_source(jax_product_matrix; have = (:A, :v), want = :M,
                                           types = (; A = Matrix{Float64}, v = Vector{Float64}))))
    # `j in 1:size(A, 2)` does not bound `v`, so the element checks `v[j]`
    # (since `4e7188a10`) and is a function rather than a `lambda`.
    @test occursin("        return A[b - 1, j - 1] * v[j - 1]\n", matrix)
    @test occursin("jax.vmap(jax.vmap(element, in_axes=(None, 0)), in_axes=(0, None))(" *
                   "jnp.arange(1, A.shape[0] + 1), jnp.arange(1, A.shape[1] + 1))", matrix)
    padded = string(jax_source(jax_product_padded; have = (:R, :w), want = :total))
    @test occursin("in_axes=(None, 0)), in_axes=(0, None))(indices", padded)
    @test occursin(r"\(indices(_\d+)? <= r_n\)\[:, None\]", padded)
    err = try
        jax_source(jax_product_padded_matrix; have = (:R, :w), want = :total)
    catch e
        e
    end
    @test err isa JAXEmissionError
    @test occursin("a comprehension over several iterators, one of whose ranges ends at data", sprint(showerror, err))

    if !rk_jax_available()
        @test_skip false
    else
        src = jax_source(jax_product_vectors; VECTORS..., want = :M)
        matrix = jax_source(jax_product_matrix; have = (:A, :v), want = :M,
                            types = (; A = Matrix{Float64}, v = Vector{Float64}))
        squares = jax_source(jax_product_squares; VECTORS..., want = :total)
        three = jax_source(jax_product_three; have = (:u, :v, :w), want = :T)
        collections = jax_source(jax_product_collections; VECTORS..., want = :M)
        for (m, n) in ((3, 4), (1, 5), (0, 3), (3, 0))
            u = [-0.4 + 0.37i for i in 1:m]
            v = [0.1 + 0.29j for j in 1:n]
            native = prepare(jax_product_vectors; have = VECTORS.have, want = :M)(u, v)
            @test size(native) == (m, n)
            @test product_matrix_value(rk_jax_evaluate(src, "kernel", (u, v)).value, m, n) == native
            A = [sin(i + 2j) for i in 1:m, j in 1:n]
            @test product_matrix_value(rk_jax_evaluate(matrix, "kernel", (A, v)).value, m, n) ==
                prepare(jax_product_matrix; have = (:A, :v), want = :M)(A, v)
            r = rk_jax_evaluate(squares, "kernel", (u, v); grad = true)
            @test r.value ≈ prepare(jax_product_squares; have = VECTORS.have, want = :total)(u, v) rtol = 1e-14 atol = 1e-15
            @test r.grad ≈ Float64[2 * sum(u[b] + v[j] for j in 1:n; init = 0.0) for b in 1:m] rtol = 1e-13 atol = 1e-14
            @test product_matrix_value(rk_jax_evaluate(collections, "kernel", (u, v)).value, m, n) ==
                prepare(jax_product_collections; have = VECTORS.have, want = :M)(u, v)
            w = [0.2, 0.7]
            T = prepare(jax_product_three; have = (:u, :v, :w), want = :T)(u, v, w)
            rows = rk_jax_evaluate(three, "kernel", (u, v, w)).value
            @test size(T) == (m, n, 2)
            m > 0 && n > 0 && @test [rows[a][b][c] for a in 1:m, b in 1:n, c in 1:2] == T
        end
        u = [-0.4 + 0.37i for i in 1:3]
        v = [0.1 + 0.29j for j in 1:4]
        for k in (jax_product_block, jax_product_reductions)
            f = prepare(k; have = VECTORS.have, want = :total)
            r = rk_jax_evaluate(jax_source(k; VECTORS..., want = :total), "kernel", (u, v); grad = true)
            @test r.value ≈ f(u, v) rtol = 1e-13
            @test r.grad ≈ rk_fd_gradient(x -> f(x, v), u) rtol = 1e-6 atol = 1e-7
        end
        R = [[1.0, 2.0, 3.0], [4.0], [5.0, 6.0]]
        w = [0.5, -0.25]
        padded = jax_source(jax_product_padded; have = (:R, :w), want = :total)
        @test rk_jax_evaluate(padded, "kernel", (R, w)).value ≈
            prepare(jax_product_padded; have = (:R, :w), want = :total)(R, w) rtol = 1e-13
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        have = (:x, :starts, :stops)
        f = prepare(jax_product_stepped; have, want = :total)
        for (starts, stops) in (([2, 4, 4, 1, 5], [3, 4, 3, 5, 4]), ([3, 5, 2], [2, 4, 1]), (Int[], Int[]))
            stepped = jax_source(jax_product_stepped; have, want = :total, data = (; starts, stops))
            r = rk_jax_evaluate(stepped, "kernel", (x, starts, stops); prepare = true, grad = true)
            @test r.value ≈ f(x, starts, stops) rtol = 1e-12 atol = 1e-14
            @test r.grad ≈ rk_fd_gradient(u -> f(u, starts, stops), x) rtol = 1e-6 atol = 1e-6
        end
    end
end

# Elements that are vectors or records with records in them, over one range or
# several, and generators over what they give. Each is held as one array per
# field, the axes of the comprehension first.
@kernel element_terms(x::Vector{Float64}, s::Float64) = begin
    value = s * sum(abs2, x)
    slope = (; x = 2 .* s .* x, s = sum(abs2, x))
end
@kernel element_records(points::Array{Float64,3}, s::Float64) = begin
    terms = [element_terms(points[:, j, k], s) for j in axes(points, 2), k in axes(points, 3)]
    values = [t.value for t in terms]
    slopes = stack(t.slope.x for t in terms)
    scales = [t.slope.s + t.value for t in terms]
    nested = [(; twice = 2 * t.value, t.slope) for t in terms]
    twice = sum(n.twice for n in nested; init = 0.0) + sum(n.slope.s for n in nested if n.twice > 3; init = 0.0)
    entries = size(terms, 2) + 10 * length(terms) + maximum(abs(p) for p in points)
end
@kernel element_row(points::Matrix{Float64}, s::Float64) = begin
    terms = [element_terms(points[:, j], s) for j in axes(points, 2)]
    slopes = stack([t.slope.x for t in terms]; dims = 1)
    second = terms[2].slope.x[1] + terms[end].value + length(terms)
    rows = [points[:, j] .* j for j in axes(points, 2)]
    joined = reduce(hcat, rows) .+ sum(rows) .+ rows[2][1]
    squares = [p^2 for p in points]
end
@kernel element_stack(points::Matrix{Float64}, n::Int) = begin
    cube = stack(points[:, j] .+ k for j in 1:n, k in 1:2)
end
@kernel element_vectors(points::Matrix{Float64}) = begin
    cube = [points[:, j] .+ k for j in axes(points, 2), k in 1:2]
    total = length(cube)
end
# Records over a padded row: its padding is no element, and neither is what
# pads a record's own vector.
@kernel element_padded(R::Vector{Vector{Float64}}) = begin
    cells = plate(R) do r
        flat = map(r) do v
            (; a = v + 1, b = 2v)
        end
        nested = map(r) do v
            (; a = v + 1, c = (; b = 2v))
        end
        products = [y.a * y.b for y in flat]
        sum(y.a * y.b for y in flat) + 10 * sum(y.a * y.c.b for y in nested) + 100 * sum(products) + 1000 * length(products)
    end
    padded = map(R) do r
        (; a = r .+ 1, b = length(r))
    end
    total = sum(cells) + sum(sum(y.a) * y.b for y in padded)
end
element_parts(x) = x isa Union{Tuple,NamedTuple} ? reduce(vcat, map(element_parts, values(x))) :
    x isa Vector && !(eltype(x) <: Number) ? reduce(vcat, map(element_parts, x); init = Float64[]) : vec(collect(Float64, x isa Number ? [x] : x))
# The driver returns an array as nested rows, the last axis fastest.
element_rows(x::AbstractArray{<:Number}) = vec(permutedims(x, ndims(x):-1:1))
element_rows(x::Number) = [x]

@testset "jax_source: comprehensions of vectors and nested records" begin
    points = [sin(i + 2j + 3k) for i in 1:2, j in 1:3, k in 1:4]
    runs = ((element_records, (:values, :slopes, :scales, :twice, :entries), (points, 1.5)),
        (element_records, (:values, :scales, :twice), (zeros(2, 0, 4), 1.5)),
        (element_row, (:slopes, :second, :joined, :squares), (points[:, :, 1], 1.5)),
        (element_padded, :total, ([[1.0, 2, 3], [4.0], [5.0, 6]],)),
        (element_stack, :cube, (points[:, :, 1], 3)))
    sources = [jax_source(k; want, (k === element_stack ? (; static = (:n,)) : (;))...) for (k, want, _) in runs]
    @test occursin("jax.vmap(jax.vmap(", string(sources[1])) && !occursin("fori_loop", string(sources[1]))
    @test_throws "`stack(generator)` gives one array" jax_source(element_vectors; want = :total)
    if rk_jax_available()
        for ((k, want, arguments), source) in zip(runs, sources)
            expected = prepare(k; want)(arguments...)
            expected = expected isa Tuple ? expected : (expected,)
            got = rk_jax_evaluate(source, "kernel", arguments)
            @test element_parts(got) ≈ reduce(vcat, map(element_rows, expected)) rtol = 1e-12
        end
        @test_throws "stacking an empty collection is not allowed" rk_jax_evaluate(sources[end], "kernel", (points[:, :, 1], 0))
    else
        @test_skip "RK_JAX_PYTHON is not set"
    end
end

end
