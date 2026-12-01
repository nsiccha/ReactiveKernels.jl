using ReactiveKernels, Test

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# A vector's adjoint or transpose is stored as the vector's one axis. What
# reads it as the matrix of one row it is used that one axis instead (snag
# jax-source-host-ce3e6f0f). A broadcast of adjoint vectors alone was typed
# Julia's 1×n matrix and stored as a vector, so `X[i, j]`, `size(X, 2)`,
# `X * v` and `sum(X; dims)` failed in Python, in `prepare_data` and while JAX
# traced. An entry `x'[1, j]`, `size(x')`, `collect(x')` and a concatenation
# of adjoint vectors read the vector's axis the same way.

# BRM's anchored smooth term: the term's basis at one anchor point, clamped to
# the term's range and read row by row.
@kernel jax_row_clamped(a::Float64, anchor::Vector{Float64}, lower::Vector{Float64},
                        upper::Vector{Float64}, modes::Vector{Int}) = begin
    X = clamp.(transpose(anchor), transpose(lower), transpose(upper))
    rows = plate(1:size(X, 1)) do i
        factors = plate(1:length(modes)) do j
            sin(modes[j] * X[i, j])
        end
        prod(factors)
    end
    total = a * sum(rows)
    return total
end
# The same term without a range reads the transposed anchor itself.
@kernel jax_row_anchor(a::Float64, anchor::Vector{Float64}, modes::Vector{Int}) = begin
    X = transpose(anchor)
    rows = plate(1:size(X, 1)) do i
        factors = plate(1:length(modes)) do j
            sin(modes[j] * X[i, j])
        end
        prod(factors)
    end
    total = a * sum(rows)
    return total
end
# Broadcasts of adjoint vectors alone: a function, a number beside one, a
# conversion and the checked square root.
@kernel jax_row_broadcasts(a::Float64, w::Vector{Float64}, k::Vector{Int}) = begin
    E = exp.(w')
    S = 2 .* w'
    C = Float64.(k')
    R = sqrt.(w')
    total = a * (E[1, 2] + S[1, 3] + C[1, 2] + R[1, 1] + size(E, 1) + 10 * size(S, 2) +
                 100 * length(C) + 1000 * size(R, 1))
    return total
end
# What reads such a broadcast as a matrix.
@kernel jax_row_consumers(a::Float64, w::Vector{Float64}, v::Vector{Float64},
                          x::Vector{Float64}) = begin
    E = exp.(w')
    product = E * v
    across = sum(E; dims = 2)
    down = sum(E; dims = 1)
    shifted = E .+ 1.0
    outer = x .* shifted
    row = E[1, :]
    column = E[:, 2]
    flat = vec(E)
    total = a * (product[1] + across[1, 1] + down[1, 2] + shifted[1, 3] + sum(outer) +
                 outer[2, 3] + sum(row) + column[1] + flat[2] + E[3] + 10 * length(product) +
                 100 * size(down, 2) + 1000 * size(outer, 1) + 10000 * length(column))
    return total
end
# An adjoint vector read without a broadcast.
@kernel jax_row_reads(a::Float64, w::Vector{Float64}) = begin
    T = w'
    sizes = size(T)
    row = T[1, :]
    column = T[:, 3]
    M = collect(T)
    total = a * (T[1, 2] + T[2] + sum(row) + column[1] + M[1, 3] + sizes[1] + 10 * sizes[2] +
                 100 * size(T, 1) + 1000 * size(T, 2) + 10000 * size(T, 3) +
                 100000 * length(column) + 1000000 * size(M, 1))
    return total
end
# Adjoint vectors as the rows of a concatenation.
@kernel jax_row_concatenation(a::Float64, w::Vector{Float64}, v::Vector{Float64},
                              A::Matrix{Float64}) = begin
    stacked = vcat(w', v')
    joined = hcat(w', v')
    appended = vcat(A, w')
    total = a * (stacked[2, 3] + joined[1, 5] + appended[3, 2] + 10 * size(stacked, 1) +
                 100 * size(joined, 2) + 1000 * size(appended, 1))
    return total
end
# A ragged row's adjoint alone in a broadcast, in its plate cell: the matrix of
# one row is padded along its second axis, so sizes and reductions read the
# row's own entries. Its padded axes were not recorded, and `sum` was refused.
@kernel jax_row_ragged(a::Float64, X::Vector{Vector{Float64}}, m::Vector{Float64}) = begin
    lp = plate(X, Ref(m)) do xr, ms
        E = exp.(a .* xr')
        cell = ms .* E
        sum(E) + size(E, 1) + 10 * size(E, 2) + sum(sum(E; dims = 2)) + sum(sum(cell; dims = 1))
    end
    total = sum(lp)
    return total
end

@testset "jax_source: adjoint vectors read as matrices of one row" begin
    w, v, x = [0.3, 1.4, 2.5], [0.5, -0.25, 1.5], [1.0, 2.0]
    cases = (
        (jax_row_anchor, (:a, :anchor, :modes), (w, [2, 3, 4])),
        (jax_row_broadcasts, (:a, :w, :k), (w, [3, 5, 8])),
        (jax_row_consumers, (:a, :w, :v, :x), (w, v, x)),
        (jax_row_reads, (:a, :w), (w,)),
        (jax_row_concatenation, (:a, :w, :v, :A), (w, v, [1.0 2.0 3.0; 4.0 5.0 6.0])),
    )
    for (spec, have, data) in cases
        native = prepare(spec; have, want = :total)(1.7, data...)
        # The values prepared on the host, then the same program traced by JAX.
        for (names, prepared) in ((Base.tail(have), true), ((), false))
            src = jax_source(spec; have, want = :total, data = names)
            @test occursin("[None, :]", string(src))
            if rk_jax_available()
                r = rk_jax_evaluate(src, :kernel, (1.7, data...); grad = true, prepare = prepared)
                @test r.value ≈ native rtol = 1e-13
                @test only(r.grad) ≈ native / 1.7 rtol = 1e-13
            else
                @test_skip false
            end
        end
    end
end

@testset "jax_source: a clamped anchor of any number of axes" begin
    have = (:a, :anchor, :lower, :upper, :modes)
    data = Base.tail(have)
    native = prepare(jax_row_clamped; have, want = :total)
    # One anchor point of `D` axes: the reported term has one, and none is a
    # term without axes. The second entry lies below its range.
    inputs(D) = ([0.3, 0.1, 1.9][1:D], fill(0.25, D), fill(2.0, D), [2, 3, 4][1:D])
    sources = String[]
    for D in (1, 3, 0)
        bound = NamedTuple{data}(inputs(D))
        src = jax_source(jax_row_clamped; have, want = :total, data = bound)
        push!(sources, string(src))
        if rk_jax_available()
            r = rk_jax_evaluate(src, :kernel, (1.7, inputs(D)...); grad = true, prepare = true)
            @test r.value ≈ native(1.7, inputs(D)...) rtol = 1e-13
            @test only(r.grad) ≈ native(1.0, inputs(D)...) rtol = 1e-13
        else
            @test_skip false
        end
    end
    # The number of axes stays a runtime input of one emitted program.
    @test all(==(first(sources)), sources)
    text = first(sources)
    @test occursin("(anchor[None, :], lower[None, :], upper[None, :])", text)

    # Traced, with the anchor differentiated: an entry inside its range moves
    # the basis, and the clamped one does not.
    traced = (:anchor, :a, :lower, :upper, :modes)
    src = jax_source(jax_row_clamped; have = traced, want = :total)
    if rk_jax_available()
        anchor, lower, upper, modes = inputs(3)
        r = rk_jax_evaluate(src, :kernel, (anchor, 1.7, lower, upper, modes); grad = true)
        at = clamp.(anchor, lower, upper)
        @test r.value ≈ 1.7 * prod(sin.(modes .* at)) rtol = 1e-13
        expected = map(eachindex(anchor)) do j
            lower[j] < anchor[j] < upper[j] || return 0.0
            1.7 * modes[j] * cos(modes[j] * at[j]) *
                prod(sin(modes[i] * at[i]) for i in eachindex(anchor) if i != j)
        end
        @test r.grad ≈ expected rtol = 1e-12
    else
        @test_skip false
    end
end

@testset "jax_source: a ragged row's adjoint alone in a broadcast" begin
    have = (:a, :X, :m)
    src = jax_source(jax_row_ragged; have, want = :total)
    # Rows of different lengths and an empty one.
    X, m = [[0.5, 1.0], Float64[], [0.1, 0.2, 0.3]], [0.3, -0.8]
    if rk_jax_available()
        r = rk_jax_evaluate(src, :kernel, (0.7, X, m); grad = true)
        @test r.value ≈ prepare(jax_row_ragged; have, want = :total)(0.7, X, m) rtol = 1e-13
        @test only(r.grad) ≈ (2 + sum(m)) * sum(sum(x .* exp.(0.7 .* x); init = 0.0) for x in X) rtol = 1e-13
    else
        @test_skip false
    end
end

# The readers that still took a transposed vector by its one stored axis
# (todo 0n1xlec): reductions, `cumsum`, `diff` and `dropdims` over `dims`,
# the `[w'; v']` literal, and a vector times a matrix of one row, which is
# Julia's outer product and involves no transposed vector.
@kernel jax_row_dims(a::Float64, w::Vector{Float64}) = begin
    T = w'
    s = sum(T; dims = 2)
    c = sum(T; dims = 1)
    p = prod(T; dims = 2)
    hi = maximum(T; dims = 2)
    lo = minimum(T; dims = 1)
    total = a * (s[1, 1] + c[1, 2] + 10 * size(c, 2) + p[1, 1] + hi[1, 1] + lo[1, 3] +
                 100 * size(lo, 1))
    return total
end
@kernel jax_row_cumulative(a::Float64, w::Vector{Float64}) = begin
    T = w'
    c = cumsum(T; dims = 2)
    k = cumsum(T; dims = 1)
    d = diff(T; dims = 2)
    v = dropdims(T; dims = 1)
    total = a * (c[1, 3] + 10 * k[1, 2] + 100 * d[1, 2] + 1000 * size(d, 2) + v[3])
    return total
end
@kernel jax_vector_times_row(a::Float64, w::Vector{Float64}, x::Vector{Float64}) = begin
    Y = permutedims(w)
    M = x * Y
    total = a * (sum(M) + M[2, 3] + 10 * size(M, 1))
    return total
end
@kernel jax_row_literal(a::Float64, w::Vector{Float64}, v::Vector{Float64}) = begin
    M = [w'; v']
    H = [w' v']
    total = a * (M[2, 3] + 10 * size(M, 1) + H[1, 5] + 100 * size(H, 2))
    return total
end

@testset "jax_source: readers of a transposed vector over dims, outer product and literals" begin
    w, v, x = [0.3, 1.4, 2.5], [0.5, -0.25, 1.5], [1.0, 2.0]
    for (spec, have, data) in ((jax_row_dims, (:a, :w), (w,)),
                               (jax_row_cumulative, (:a, :w), (w,)),
                               (jax_vector_times_row, (:a, :w, :x), (w, x)),
                               (jax_row_literal, (:a, :w, :v), (w, v)))
        native = prepare(spec; have, want = :total)(1.7, data...)
        # On the host (`prepare_data` reads the data) and traced by JAX.
        for (names, prepared) in ((Base.tail(have), true), ((), false))
            src = jax_source(spec; have, want = :total, data = names)
            if rk_jax_available()
                r = rk_jax_evaluate(src, :kernel, (1.7, data...); prepare = prepared, grad = true)
                @test r.value ≈ native rtol = 1e-13
                @test only(r.grad) ≈ native / 1.7 rtol = 1e-13
            else
                @test_skip false
            end
        end
    end
end
