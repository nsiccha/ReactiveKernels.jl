module JAXIndexArraysTests
# Integer index arrays of any rank in `jax_source` (snag `jax-source-refus-1545eea9`).
# Julia indexes each axis on its own: `V[I]` has `I`'s shape, `M[J, K]` reads
# the product of `J` and `K`, and `A[2, :, J]` keeps the slice's axis first.
# NumPy pairs several index arrays, and puts their axes first when a slice
# separates them from an integer index, so those translate axis by axis. Each
# result is weighted by an array of Julia's shape, so a transposed or paired
# translation fails or changes the value.
using ReactiveKernels, Test
include("jax_python.jl")

# A parameter vector gathered by an index matrix, then reduced along rows.
@kernel function weighted_gathers(b, W, I)
    loc = vec(sum(W .* b[I]; dims = 2))
    total = sum(abs2, loc)
    return total
end

function weighted_gathers_grad(b, W, I)
    loc = vec(sum(W .* b[I]; dims = 2))
    g = zero(b)
    for j in axes(I, 1), m in axes(I, 2)
        g[I[j, m]] += 2 * loc[j] * W[j, m]
    end
    g
end

@testset "a vector gathered by an index matrix has the matrix's shape" begin
    b = [0.5, -1.25, 2.0, 0.75]
    W = [0.2 0.8; 1.0 0.0; 0.3 0.7]
    I = [1 3; 4 4; 2 1]
    native = prepare(weighted_gathers; have = (:b, :W, :I), want = :total)
    src = jax_source(weighted_gathers; have = (:b, :W, :I), want = :total,
                     types = (; b = Vector{Float64}, W = Matrix{Float64}, I = Matrix{Int}))
    @test occursin("b[I - 1]", string(src))
    # As data, the index matrix and weights are prepared once.
    prepared = jax_source(weighted_gathers; have = (:b, :W, :I), want = :total, data = (; W, I),
                          types = (; b = Vector{Float64}))
    if rk_jax_available()
        result = rk_jax_evaluate(src, :kernel, (b, W, I); grad = true)
        @test result.value ≈ native(b, W, I)
        @test result.grad ≈ weighted_gathers_grad(b, W, I)
        result = rk_jax_evaluate(prepared, :kernel, (b, W, I); grad = true, prepare = true)
        @test result.value ≈ native(b, W, I)
        @test result.grad ≈ weighted_gathers_grad(b, W, I)
    end
end

# Each read keeps Julia's axes, which the weights' shapes pin.
@kernel function placed_gathers(M, A, I, J, K, Wr, Wc, Wp, Ws, Wl)
    rows = M[I, :]        # size(I)..., size(M, 2)
    cols = M[:, I]        # size(M, 1), size(I)...
    pairs = M[J, K]       # length(J), length(K)
    sliced = A[2, :, J]   # size(A, 2), length(J)
    linear = M[I]         # size(I)
    total = sum(rows .* Wr) + sum(cols .* Wc) + sum(pairs .* Wp) + sum(sliced .* Ws) +
            sum(linear .* Wl)
    return total
end

@testset "index arrays beside other indices keep Julia's axes" begin
    M = reshape([0.1 * k - 0.3 * (k % 3) for k in 1:20], 4, 5)
    A = reshape([0.05 * k for k in 1:60], 3, 4, 5)
    I = [1 4 2; 3 3 1]
    J = [3, 1]
    K = [5, 2, 2]
    Wr = reshape(collect(1.0:30.0), 2, 3, 5) ./ 7
    Wc = reshape(collect(1.0:24.0), 4, 2, 3) ./ 5
    Wp = [1.0 -2.0 0.5; 0.25 3.0 -1.0]
    Ws = [1.0 2.0; -1.0 0.5; 3.0 0.0; 0.25 -0.75]
    Wl = [2.0 -1.0 0.5; 1.5 0.0 -3.0]
    data = (A, I, J, K, Wr, Wc, Wp, Ws, Wl)
    have = (:M, :A, :I, :J, :K, :Wr, :Wc, :Wp, :Ws, :Wl)
    native = prepare(placed_gathers; have, want = :total)
    # The total is linear in `M`: its gradient is the total at each unit matrix.
    E(k) = (U = zeros(4, 5); U[k] = 1.0; U)
    grad = [native(E(k), data...) - native(zeros(4, 5), data...) for k in 1:20]
    types = (; M = Matrix{Float64}, A = Array{Float64,3}, I = Matrix{Int}, J = Vector{Int},
             K = Vector{Int}, Wr = Array{Float64,3}, Wc = Array{Float64,3},
             Wp = Matrix{Float64}, Ws = Matrix{Float64}, Wl = Matrix{Float64})
    src = jax_source(placed_gathers; have, want = :total, types)
    text = string(src)
    @test occursin("M[I - 1, :]", text)
    @test occursin("M[:, I - 1]", text)
    @test occursin("M[jnp.expand_dims(J - 1, (1,)), jnp.expand_dims(K - 1, (0,))]", text)
    @test occursin("A[1, jnp.expand_dims(jnp.arange(A.shape[1]), (1,)), jnp.expand_dims(J - 1, (0,))]", text)
    if rk_jax_available()
        result = rk_jax_evaluate(src, :kernel, (M, data...); grad = true)
        @test result.value ≈ native(M, data...)
        @test vec(reduce(hcat, result.grad)') ≈ grad
    end
end

# Writes through the same indices: a scatter has Julia's shape too.
@traceable function scattered_slices(V, J)
    out = zeros(3, 4, 5)
    out[2, :, J] = V
    out
end
@traceable function scattered_pairs(P, J, K)
    out = zeros(4, 5)
    out[J, K] = P
    out
end

@kernel function placed_writes(a, V, P, J, K, WS, WP)
    S = scattered_slices(a .* V, J)
    Q = scattered_pairs(a .* P, J, K)
    total = sum(S .* WS) + sum(Q .* WP)
    return total
end

# The same writes, of data alone: `prepare_data` computes them in NumPy.
@kernel function prepared_writes(a, V, P, J, K, WS, WP)
    S = scattered_slices(V, J)
    Q = scattered_pairs(P, J, K)
    total = a * (sum(S .* WS) + sum(Q .* WP))
    return total
end

@testset "writes through index arrays keep Julia's axes, on the device and the host" begin
    V = [1.0 -2.0; 0.5 3.0; -1.5 0.25; 2.0 1.0]
    P = [1.0 2.0 3.0; -4.0 5.0 -6.0]
    J = [3, 1]
    K = [5, 2, 4]
    WS = reshape([sin(k) for k in 1:60], 3, 4, 5)
    WP = reshape([cos(k) for k in 1:20], 4, 5)
    have = (:a, :V, :P, :J, :K, :WS, :WP)
    args = (0.75, V, P, J, K, WS, WP)
    for kernel in (placed_writes, prepared_writes)
        native = prepare(kernel; have, want = :total)
        expected = native(args...)
        slope = native(1.0, args[2:end]...)
        device = jax_source(kernel; have, want = :total,
                            types = (; a = Float64, V = Matrix{Float64}, P = Matrix{Float64},
                                     J = Vector{Int}, K = Vector{Int}, WS = Array{Float64,3},
                                     WP = Matrix{Float64}))
        host = jax_source(kernel; have, want = :total, data = (; V, P, J, K, WS, WP),
                          types = (; a = Float64))
        rk_jax_available() || continue
        for (src, prepare) in ((device, false), (host, true))
            result = rk_jax_evaluate(src, :kernel, args; grad = true, prepare)
            @test result.value ≈ expected
            @test result.grad ≈ slope
        end
    end
end

# A number list that `prepare_data` builds, read at an index matrix.
@traceable function listed_halves(n, I)
    v = [0.5]
    for k in 2:n
        push!(v, k / 2)
    end
    v[I]
end

@kernel function listed_gathers(a, n, I, W)
    halves = listed_halves(n, I)
    total = a * sum(halves .* W)
    return total
end

@testset "a host list read at an index matrix is an array of its shape" begin
    I = [1 3 2; 4 4 1]
    W = [1.0 -1.0 2.0; 0.5 3.0 -2.0]
    have = (:a, :n, :I, :W)
    native = prepare(listed_gathers; have, want = :total)
    src = jax_source(listed_gathers; have, want = :total, data = (; n = 4, I, W),
                     types = (; a = Float64))
    if rk_jax_available()
        result = rk_jax_evaluate(src, :kernel, (0.5, 4, I, W); grad = true, prepare = true)
        @test result.value ≈ native(0.5, 4, I, W)
        @test result.grad ≈ native(1.0, 4, I, W)
    end
end

# Each padded plate row read at a shared index matrix.
@kernel function cell_gathers(a, rows, I)
    cells = plate(rows, Ref(I)) do row, idx
        a * sum(row[idx] .* idx)
    end
    total = sum(cells)
    return total
end

@testset "a padded row read at an index matrix, in every plate layout" begin
    rows = [[0.5, -1.0, 2.0], [1.5, 0.25, -0.5, 3.0], [2.0, 1.0, 4.0]]
    I = [1 3; 2 2; 3 1]
    have = (:a, :rows, :I)
    native = prepare(cell_gathers; have, want = :total)
    for layout in (:padded, :groups, :chains)
        src = jax_source(cell_gathers; have, want = :total, data = (; rows, I),
                         types = (; a = Float64), plate_layout = layout)
        rk_jax_available() || continue
        result = rk_jax_evaluate(src, :kernel, (0.75, rows, I); grad = true, prepare = true)
        @test result.value ≈ native(0.75, rows, I)
        @test result.grad ≈ native(1.0, rows, I)
    end
end

# Groups of rows have no layout for a matrix of them (`jax_source` translates
# ragged values of rank 1), so this read stays refused, with its reason.
@kernel function ragged_matrix_read(x, I)
    picked = x[I]
    total = sum(sum, picked)
    return total
end

@testset "an index matrix into a ragged array is refused by name" begin
    err = try
        jax_source(ragged_matrix_read; have = (:x, :I), want = :total,
                   types = (; x = Vector{Vector{Float64}}, I = Matrix{Int}))
        nothing
    catch e
        e
    end
    @test err isa ReactiveKernels.JAXEmissionError
    @test occursin("an index array of rank 2 or more into a ragged array", sprint(showerror, err))
end

end
