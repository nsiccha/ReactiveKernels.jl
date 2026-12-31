using ReactiveKernels, DifferentiationInterface, LinearAlgebra, Test
import Enzyme

# A plate whose cells multiply a vector of their own by a matrix every cell
# shares runs as matrix products over tiles of its cells (src/plate_batching.jl,
# snag `plate-of-per-row-d1b4ed43`). Values and gradients agree with the cell
# loop (`RK_BATCHED_PLATES=0`) to rounding: the products and the row sums add in
# another order. Every shape the batched form does not cover keeps the cell loop,
# and the tests below pin both directions.
module PlateBatchingKernels
using ReactiveKernels, LinearAlgebra, StaticArrays

# A random-Fourier-feature field per cell and a Gaussian density of it: the
# reported shape, with the cell's arithmetic written as RK statements.
@kernel field(θ::Vector{Float64}, frequency::Matrix{Float64}, coordinates::Vector{Vector{Float64}},
              y::Matrix{Float64}, idx::Vector{Int}, C::Int) = begin
    D = size(frequency, 1)
    F = size(frequency, 2)
    nz = 2 * F * C
    lengths = exp.(θ[(nz + 1):(nz + D)])
    amplitude = exp(θ[nz + D + 1])
    correlation = reshape(θ[(nz + D + 2):(nz + D + 1 + C * C)], C, C)
    Z = reshape(θ[1:nz], C, 2 * F)
    Zc = Z[:, 1:2:(2 * F)]
    Zs = Z[:, 2:2:(2 * F)]
    scale = amplitude / sqrt(F)
    dens = plate(idx, coordinates) do i, c
        phase = transpose(frequency ./ lengths) * c
        raw = Zc * cos.(phase) .+ Zs * sin.(phase)
        value = (correlation * raw) .* scale
        -0.5 * sum(abs2, value .- y[i, :])
    end
    total = sum(dens)
    return total
end

# The product with W makes this plate eligible for a tile. The masked term
# is the dot product, so the product and dot use different cell inputs.
@kernel mask_right(q, r::Vector{Vector{Float64}}, W::Matrix{Float64}, u) = begin
    total::Float64 = sum(plate(q, r) do x, z
        dot(x, u) + sum(W * z)
    end)
end
@kernel mask_left(q, r::Vector{Vector{Float64}}, W::Matrix{Float64}, u) = begin
    total::Float64 = sum(plate(q, r) do x, z
        dot(u, x) + sum(W * z)
    end)
end
@kernel mask_shift(θ::Vector{Float64}, q::Vector{Vector{Float64}}, u, W::Matrix{Float64}) = begin
    total::Float64 = sum(plate(q) do x
        dot(x .+ θ, u) + sum(W * x)
    end)
end

# The same field, partitioned by a label of its cells.
@kernel labelled(θ::Vector{Float64}, frequency::Matrix{Float64}, coordinates::Vector{Vector{Float64}},
                 y::Matrix{Float64}, idx::Vector{Int}, C::Int, label::Vector{Int}) = begin
    D = size(frequency, 1)
    F = size(frequency, 2)
    nz = 2 * F * C
    lengths = exp.(θ[(nz + 1):(nz + D)])
    Z = reshape(θ[1:nz], C, 2 * F)
    Zc = Z[:, 1:2:(2 * F)]
    Zs = Z[:, 2:2:(2 * F)]
    dens = plate(idx, coordinates) do i, c
        phase = transpose(frequency ./ lengths) * c
        raw = Zc * cos.(phase) .+ Zs * sin.(phase)
        -0.5 * sum(abs2, raw .- y[i, :])
    end
    return dens
end

@kernel integer_product(q::Vector{Vector{Float64}}, A::Matrix{Int}) = begin
    total::Float64 = sum(plate(q) do x
        sum(A * x)
    end)
end

@kernel weighted_product(q::Vector{Vector{Float64}}, A::Matrix{Int}, θ::Vector{Float64}) = begin
    total::Float64 = sum(plate(q) do x
        sum(A * (θ .* x))
    end)
end

@kernel product_cells(q, A) = begin
    out = plate(q) do x
        A * x
    end
    return out
end

@kernel adjoint_entry(q, A, j::Int) = begin
    out = plate(q) do x
        vec(x' * A)[j]
    end
    return out
end

@kernel transpose_entry(q, A, j::Int) = begin
    out = plate(q) do x
        vec(transpose(x) * A)[j]
    end
    return out
end

@kernel lower_product(q::Vector{Vector{Float64}}, L::Matrix{Float64}) = begin
    A = LowerTriangular(L)
    total::Float64 = sum(plate(q) do x
        sum(A * x)
    end)
end

@kernel upper_product(q::Vector{Vector{Float64}}, L::Matrix{Float64}) = begin
    A = UpperTriangular(L)
    total::Float64 = sum(plate(q) do x
        sum(A * x)
    end)
end

# Two shared matrices in front of the cell's vector.
@kernel low_rank(U::Matrix{Float64}, V::Matrix{Float64}, x::Vector{Vector{Float64}}, a::Float64) = begin
    out = plate(x) do c
        sum(abs2, a * U * V' * c)
    end
    total = sum(out)
    return total
end

# The field itself, a vector per cell.
@kernel rows(θ::Vector{Float64}, frequency::Matrix{Float64}, coordinates::Vector{Vector{Float64}},
             C::Int) = begin
    F = size(frequency, 2)
    Z = reshape(θ[1:(2 * F * C)], C, 2 * F)
    Zc = Z[:, 1:2:(2 * F)]
    Zs = Z[:, 2:2:(2 * F)]
    values = plate(coordinates) do c
        phase = transpose(frequency) * c
        Zc * cos.(phase) .+ Zs * sin.(phase)
    end
    return values
end

# Numbers per cell around one product: a shared vector read as a row, a cell
# number scaling a vector, a cell's vector read at a shared position, and a
# scalar function of cell numbers.
@kernel mixed(W::Matrix{Float64}, u::Vector{Float64}, x::AbstractVector{Vector{Float64}},
              s::Vector{Float64}, k::Int) = begin
    out = plate(x, s) do v, t
        w = W * v
        z = (w .+ u) .* t
        exp(t) * z[k] + sum(z) / t - abs2(t)
    end
    return out
end

# A plate of numbers: nothing to batch.
@kernel numbers(a::Vector{Float64}, b::Vector{Float64}) = begin
    out = plate(a, b) do x, y
        exp(x) * y + 1.0
    end
    return out
end

# A statement without a batched form runs cell by cell inside each tile, after
# the batched ones: a helper of the cell's vector. (`@rkppl` fuses a field with
# its observations' densities, whose lazy-branch laws run so; its test is
# ReactiveKernelsPPL's `test_batched_field_plates.jl`.) A lazy branch whose arms
# are graphs of their own (a lane branch, below) keeps the cell loop for now.
pick(v) = v[1] > 0 ? v : -v
@kernel helper(W::Matrix{Float64}, x::Vector{Vector{Float64}}) = begin
    out = plate(x) do v
        w = W * v
        sum(pick(w))
    end
    return out
end
@kernel branched(W::Matrix{Float64}, x::Vector{Vector{Float64}}, y::Vector{Float64}) = begin
    out = plate(x, y) do v, t
        w = W * v
        s = sum(abs2, w)
        t > 0 ? -0.5 * (t - s)^2 : -Inf
    end
    total = sum(out)
    return total
end

# A product of a matrix that differs by cell has no batched form: the cell loop.
@kernel per_cell_matrix(u::Vector{Float64}, x::Vector{Vector{Float64}}) = begin
    out = plate(x) do v
        M = reshape(v, 2, 2)
        sum(M * u)
    end
    return out
end

@kernel field_siblings(θ::Vector{Float64}, frequency::Matrix{Float64},
                       coordinates::Vector{SVector{2,Float64}},
                       y_cols::Matrix{Float64}, order::Vector{Int}, idx::Vector{Int}, C::Int) = begin
    D = size(frequency, 1)
    F = size(frequency, 2)
    nz = 2 * F * C
    lengths = exp.(θ[(nz + 1):(nz + D)])
    amplitude = exp(θ[nz + D + 1])
    correlation = reshape(θ[(nz + D + 2):(nz + D + 1 + C * C)], C, C)
    Z = reshape(θ[1:nz], C, 2 * F)
    Zc = Z[:, 1:2:(2 * F)]
    Zs = Z[:, 2:2:(2 * F)]
    scale = amplitude / sqrt(F)
    Fscaled = frequency ./ lengths
    dens = plate(idx, coordinates) do i, c
        phase = vec(transpose(c) * Fscaled)
        raw = Zc * (@. cos(phase)) .+ Zs * (@. sin(phase))
        value = (correlation * raw) .* scale
        diff = @. value - y_cols[:, order[i]]
        -0.5 * dot(diff, diff)
    end
    total = sum(dens)
    return total
end
end

const B = PlateBatchingKernels
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
_batched(kernel) = occursin("_PLATE_BATCH_TILE", sprint(print, code_expr(kernel)))
_baseline(f) = withenv(f, "RK_BATCHED_PLATES" => "0")
_close(a, b; rtol = 1e-12) = all(isapprox.(a, b; rtol, atol = rtol * maximum(x -> maximum(abs, x), b)))
# A preparation that takes a plan's non-allocating program wherever its ordinary
# one runs no plate as matrix products (ReactiveKernelsPPL's `:auto` sampler)
# decides before lowering whether a plate may batch (`_may_batch_plates`). Over a
# batched plate it keeps the ordinary, batched kernel.
function _selecting(spec, exemplars; kwargs...)
    selection = ReactiveKernels._NonallocatingSelection(Returns(true))
    kernel = prepare(ReactiveKernels.plan(spec; kwargs...); exemplars, _nonallocating = selection)
    kernel isa ReactiveKernels.PreparedKernel && _batched(kernel)
end

@testset "a false entry in a shared dot product suppresses nonfinite values" begin
    W = Matrix(1.0I, 2, 2)
    for spec in (B.mask_right, B.mask_left), u in
            (Bool[1, 0], view(Bool[1, 1, 0], 1:2:3), BitVector([1, 0]), Bool[0, 0])
        q = [[1.0, 2.0] for _ in 1:32]
        k = prepare(spec; exemplars = (q, q, W, u))
        bound = prepare(spec; bound = (; u), exemplars = (q, q, W))
        @test _batched(k) && _batched(bound)
        for n in (32, 256, 257)
            cells = [[1.0, 2.0] for _ in 1:n]
            r = deepcopy(cells)
            for x in (NaN, Inf, -Inf, 2.0)
                cells[end][2] = x
                expected = sum(dot(v, u) + 3 for v in cells)
                @test k(cells, r, W, u) == expected
                @test bound(cells, r, W) == expected
            end
        end
    end

    # Conversely a shared floating vector can contain a masked nonfinite
    # entry. Here the Boolean vectors belong to the separate cells.
    q = [Bool[1, 0] for _ in 1:32]
    r = [[1.0, 2.0] for _ in 1:32]
    for spec in (B.mask_right, B.mask_left)
        args = (q, r, W, [1.0, NaN])
        k = prepare(spec; exemplars = args)
        @test _batched(k)
        @test k(args...) == 128.0
    end

    for T in (Float32, Float64)
        V = T[1 NaN; 2 Inf; 3 -Inf]
        @test ReactiveKernels._plate_batch_dot_inv(V, Bool[1, 0]) == T[1, 2, 3]
        @test all(isnan, ReactiveKernels._plate_batch_dot_inv(V, T[1, 0]))
        @test_throws DimensionMismatch ReactiveKernels._plate_batch_dot_inv(V, Bool[1])
    end

    args = ([0.0, 0.0], r, Bool[1, 0], W)
    k = prepare(B.mask_shift; exemplars = args)
    @test _batched(k)
    ad = prepare_ad(k, BACKEND, args...; active = :θ)
    for x in (NaN, Inf, -Inf, 0.0)
        θ = [0.0, x]
        @test ad_value_and_gradient(ad, θ, r, args[3], W) == (128.0, [32.0, 0.0])
    end
end

function _field_arguments(; rows = 40, C = 3, F = 8, D = 2, seed = 7)
    state = UInt64(seed)
    next() = (state = state * 6364136223846793005 + 1442695040888963407;
              ((state >> 11) % 1_000_000) / 1_000_000 - 0.5)
    frequency = [next() * 3 for _ in 1:D, _ in 1:F]
    correlation = Matrix(1.0I(C)) .+ 0.1
    θ = vcat([next() for _ in 1:(2F * C)], fill(log(1.5), D), log(0.7), vec(correlation))
    coordinates = [[next() for _ in 1:D] for _ in 1:rows]
    y = [next() for _ in 1:rows, _ in 1:C]
    (θ, frequency, coordinates, y, collect(1:rows), C)
end

@testset "a plate of products runs as matrix products over tiles of its cells" begin
    # One tile, several tiles with a partial last tile, and exactly one tile.
    for rows in (5, 600, 256)
        args = _field_arguments(; rows)
        prepared = prepare(B.field; exemplars = args)
        baseline = _baseline(() -> prepare(B.field; exemplars = args))
        @test _batched(prepared)
        @test !_batched(baseline)
        @test _selecting(B.field, args)
        θ = copy(args[1])
        @test prepared(args...) ≈ baseline(args...) rtol = 1e-12
        @test args[1] == θ
        ad = prepare_ad(prepared, BACKEND, args...; active = :θ)
        ad_baseline = prepare_ad(baseline, BACKEND, args...; active = :θ)
        value, gradient = ad_value_and_gradient(ad, args...)
        value_baseline, gradient_baseline = ad_value_and_gradient(ad_baseline, args...)
        @test value ≈ value_baseline rtol = 1e-12
        @test _close(gradient, gradient_baseline; rtol = 1e-10)
    end
end

@testset "a vector per cell is stored as its row" begin
    args = _field_arguments(; rows = 300)
    rowargs = (args[1], args[2], args[3], args[6])
    prepared = prepare(B.rows; exemplars = rowargs)
    baseline = _baseline(() -> prepare(B.rows; exemplars = rowargs))
    @test _batched(prepared)
    @test _selecting(B.rows, rowargs)
    values, expected = prepared(rowargs...), baseline(rowargs...)
    @test values isa Vector{Vector{Float64}}
    @test length(values) == length(expected)
    @test all(_close(v, e) for (v, e) in zip(values, expected))
end

@testset "stored zeros in a matrix multiply every cell value" begin
    A = [1 0; 1 0]
    q = [[1.0, 2.0] for _ in 1:32]
    k = prepare(B.integer_product; exemplars = (q, A))
    bound = prepare(B.integer_product; bound = (; A), exemplars = (q,))
    @test _batched(k)
    @test _batched(bound)
    @test k(q, A) == bound(q) == 64.0
    for (n, i) in ((1, 1), (32, 5), (513, 513))
        cells = [[1.0, 2.0] for _ in 1:n]
        for value in (NaN, Inf, -Inf, 2.0)
            cells[i][2] = value
            saved = deepcopy(cells)
            expected = sum(x -> sum(A * x), cells)
            @test isequal(k(cells, A), expected)
            @test isequal(bound(cells), expected)
            @test isequal(k(cells, ones(Int, 2, 2)), sum(x -> 2 * sum(x), cells))
            @test isequal(cells, saved)
            @test A == [1 0; 1 0]
        end
    end
    @test k([Float64[] for _ in 1:32], zeros(Int, 2, 0)) == 0.0
    @test k(Vector{Float64}[], A) == 0.0
    q[5][2] = Inf
    @test_throws DimensionMismatch k(q, zeros(Int, 2, 3))
    @test_throws DimensionMismatch bound([[x; 0.0] for x in q])
    @test_throws DimensionMismatch k([q; [[1.0]]], A)
    q[5][2] = 2.0
    args = (q, [1 0; 1 1], [3.0, 4.0])
    weighted = prepare(B.weighted_product; exemplars = args)
    @test _batched(weighted)
    ad = prepare_ad(weighted, BACKEND, args...; active = :θ)
    @test ad_value_and_gradient(ad, args...) == (448.0, [64.0, 64.0])

    # Inspect the rows themselves. The sum could hide a NaN in just one row.
    D = [1 0; 1 1]
    F = Float64.(D)
    for (matrix, T, checked) in (
            (D, Float32, true),
            (Int32.(D), Float64, true),
            (Int8.(D), Float32, true),
            (Float16.(D), Float64, true),
            (UInt32.(D), Float64, true),
            (Float16.(D), Float16, true),
            (transpose([1 1; 0 1]), Float64, true),
            ([1 1; 0 1]', Float32, true),
            (Symmetric(D), Float64, true),
            (Hermitian(D), Float32, true),
            (Symmetric(Float32.(D)), Float64, true),
            (Hermitian(Float32.(D)), Float64, true),
            (Symmetric(F), Float32, true),
            (Hermitian(F), Float32, true),
            (view(D, :, :), Float64, true),
            (view(repeat(F, inner = (2, 1)), 1:2:4, :), Float64, true),
            (transpose(view(permutedims(D), :, :)), Float64, true),
            (reshape(view(vec(copy(D)), 1:4), 2, 2), Float64, true),
            (Symmetric(view(D, :, :)), Float64, true),
            (PermutedDimsArray(permutedims(D), (2, 1)), Float64, true),
            (PermutedDimsArray(permutedims(F), (2, 1)), Float64, true),
            (LowerTriangular(D), Float64, true),
            (UpperTriangular(permutedims(D)), Float64, true),
            (LowerTriangular(F), Float64, true),
            (UpperTriangular(permutedims(F)), Float64, true),
            (Diagonal([1, 1]), Float64, false),
            (Matrix{Bool}(D), Float64, false),
            (F, Float32, false),
            (view(F, :, :), Float64, false),
            (view([zeros(1, 4); zeros(2, 1) F zeros(2, 1)], 2:3, 2:3), Float64, false),
            (reshape(view(vec(F), 1:4), 2, 2), Float64, false),
            (transpose(view(permutedims(F), :, :)), Float64, false),
            (view(Float32.(F), :, :), Float32, false),
            (Symmetric(F), Float64, false),
            (transpose(F), Float64, false))
        values = [T[1, 2] for _ in 1:32]
        f = prepare(B.product_cells; exemplars = (values, matrix))
        @test _batched(f)
        @test occursin("_plate_batch_checked_product", string(code_expr(f))) == checked
        for column in 1:2, v in (Inf, -Inf, NaN, 2)
            values[5][column] = T(v)
            expected = map(x -> matrix * x, values)
            got = f(values, matrix)
            @test isequal(got, expected)
            @test typeof(got[5]) === typeof(expected[5])
        end
    end

    # Inspect each product entry. Summing a row could mask the missing NaN.
    for matrix in (D, LowerTriangular(F)), (kernel, row) in
            ((B.adjoint_entry, adjoint), (B.transpose_entry, transpose))
        values = [[1.0, 2.0] for _ in 1:32]
        f = prepare(kernel; exemplars = (values, matrix, 1))
        @test _batched(f)
        @test occursin("_plate_batch_checked_product", string(code_expr(f)))
        for column in 1:2, v in (Inf, -Inf, NaN, 2.0)
            values[5][column] = v
            for j in 1:2
                expected = map(x -> vec(row(x) * matrix)[j], values)
                @test isequal(f(values, matrix, j), expected)
            end
        end
    end

    # A row reads 1 and 2. Each stored entry gets the sum of its column's
    # inputs over the 32 cells. The unused half has zero derivative.
    L = [1.0 3.0; 4.0 2.0]
    for (kernel, value, slope) in (
            (B.lower_product, 288.0, [32.0 0.0; 32.0 64.0]),
            (B.upper_product, 352.0, [32.0 64.0; 0.0 64.0]))
        f = prepare(kernel; exemplars = (q, L))
        @test _batched(f)
        @test occursin("_plate_batch_checked_product", string(code_expr(f)))
        @test f(q, L) == value
        gradient = prepare_ad(f, BACKEND, q, L; active = :L)
        @test ad_value_and_gradient(gradient, q, L) == (value, slope)
    end
end

@testset "numbers, shared rows, columns and scalar calls around a product" begin
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    u = [0.25, -0.5]
    x = [[0.1i, -0.2, 0.05i] for i in 1:20]
    s = collect(range(0.5, 2.0; length = 20))
    args = (W, u, x, s, 2)
    prepared = prepare(B.mixed; exemplars = args)
    baseline = _baseline(() -> prepare(B.mixed; exemplars = args))
    @test _batched(prepared)
    @test _selecting(B.mixed, args)
    @test _close(prepared(args...), baseline(args...))
end

@testset "shared matrices apply to the cells' vectors from the right" begin
    n, r = 1500, 3
    U = [sin(i * j) for i in 1:n, j in 1:r]
    V = [cos(i + j) for i in 1:n, j in 1:r]
    x = [[sin(i * k / 7) for i in 1:n] for k in 1:20]
    args = (U, V, x, 0.5)
    prepared = prepare(B.low_rank; exemplars = args)
    @test _batched(prepared)
    @test prepared(args...) ≈ sum(sum(abs2, 0.5 * (U * (V' * c))) for c in x) rtol = 1e-10
    # `U * V'` alone would take n * n numbers.
    prepared(args...)
    @test @allocated(prepared(args...)) < 8 * n * n / 4
end

@testset "a partition runs its rows batched" begin
    args = _field_arguments(; rows = 400)
    label = [mod1(7k, 5) for k in 1:400]
    have = (:θ, :frequency, :coordinates, :y, :idx, :C, :label, :which)
    spec = plate_partition(B.labelled, :dens; by = :label, index = :which)
    exemplars = (args..., label, 1)
    k = prepare(spec; have, want = :partition_total, exemplars)
    baseline = _baseline(() -> prepare(spec; have, want = :partition_total, exemplars))
    @test _batched(k)
    @test !_batched(baseline)
    @test _selecting(spec, exemplars; have, want = :partition_total)
    whole = prepare(B.labelled; exemplars = (args..., label))
    ad = prepare_ad(k, BACKEND, exemplars...; active = :θ)
    ad_baseline = prepare_ad(baseline, BACKEND, exemplars...; active = :θ)
    for which in (1, 3, 5)
        call = (args..., label, which)
        expected = sum(whole(args..., label)[label .== which])
        @test k(call...) ≈ expected rtol = 1e-12
        @test k(call...) ≈ baseline(call...) rtol = 1e-12
        value, gradient = ad_value_and_gradient(ad, call...)
        value_baseline, gradient_baseline = ad_value_and_gradient(ad_baseline, call...)
        @test value ≈ value_baseline rtol = 1e-12
        @test _close(gradient, gradient_baseline; rtol = 1e-10)
    end
end

@testset "an empty plate and ragged vectors run the cell loop; cells in a view run batched" begin
    args = _field_arguments(; rows = 12)
    prepared = prepare(B.field; exemplars = args)
    baseline = _baseline(() -> prepare(B.field; exemplars = args))
    @test _batched(prepared)
    # No cells: the batched form is never reached.
    empty = (args[1], args[2], Vector{Float64}[], zeros(0, args[6]), Int[], args[6])
    @test prepared(empty...) == baseline(empty...)
    # Vectors of several lengths have no tile matrix: the cell loop runs, and its
    # values are the baseline's bit for bit. A broadcast over the longer vectors
    # throws in both.
    ragged = [isodd(k) ? [c; 0.0] : c for (k, c) in enumerate(args[3])]
    @test_throws DimensionMismatch baseline(args[1], args[2], ragged, args[4], args[5], args[6])
    @test_throws DimensionMismatch prepared(args[1], args[2], ragged, args[4], args[5], args[6])
    # A kernel prepared from exemplars is called with their types only. Cells
    # held in a view are read one by one like any other vector's: batched.
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    u = [0.25, -0.5]
    x = view([[0.1i, -0.2, 0.05i] for i in 1:30], 3:22)
    s = collect(range(0.5, 2.0; length = 20))
    viewed = prepare(B.mixed; exemplars = (W, u, x, s, 2))
    viewed_baseline = _baseline(() -> prepare(B.mixed; exemplars = (W, u, x, s, 2)))
    @test _batched(viewed)
    @test _selecting(B.mixed, (W, u, x, s, 2))
    @test _close(viewed(W, u, x, s, 2), viewed_baseline(W, u, x, s, 2))
end

@testset "a statement without a batched form runs cell by cell inside the tile" begin
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    x = [[0.1i, -0.2, 0.05i] for i in 1:300]
    y = [isodd(i) ? 0.2i : -1.0 for i in 1:300]
    helper = prepare(B.helper; exemplars = (W, x))
    @test _batched(helper)
    @test _selecting(B.helper, (W, x))
    @test _close(helper(W, x), [sum(B.pick(W * v)) for v in x])
    # A lane branch: the cell loop.
    branched = prepare(B.branched; exemplars = (W, x, y))
    @test !_batched(branched)
    @test branched(W, x, y) == -Inf
end

@testset "plates without a product, without a form, or without exemplars keep the cell loop" begin
    a, b = collect(0.1:0.1:2.0), collect(2.0:-0.1:0.1)
    numbers = prepare(B.numbers; exemplars = (a, b))
    @test !_batched(numbers)
    @test numbers(a, b) == exp.(a) .* b .+ 1.0
    u = [0.5, -0.25]
    x = [[0.1i, -0.2, 0.3, 0.05i] for i in 1:10]
    matrices = prepare(B.per_cell_matrix; exemplars = (u, x))
    @test !_batched(matrices)
    @test matrices(u, x) == [sum(reshape(v, 2, 2) * u) for v in x]
    @test !_batched(prepare(B.field))
end

@testset "SVector coordinates, vec(transpose(c) * A), column slices, indirect indices, @., and dot batch" begin
    args = _field_arguments(; rows = 80)
    θ, frequency, coords_vec, y, idx, C = args
    coords_svec = [B.StaticArrays.SVector{2,Float64}(c[1], c[2]) for c in coords_vec]
    order = reverse(collect(1:80))
    y_cols = permutedims(y[order, :])
    sib_args = (θ, frequency, coords_svec, y_cols, order, idx, C)
    prepared = prepare(B.field_siblings; exemplars = sib_args)
    baseline = _baseline(() -> prepare(B.field_siblings; exemplars = sib_args))
    @test _batched(prepared)
    @test !_batched(baseline)
    @test _selecting(B.field_siblings, sib_args)
    @test prepared(sib_args...) ≈ baseline(sib_args...) rtol = 1e-12
    ad = prepare_ad(prepared, BACKEND, sib_args...; active = :θ)
    ad_baseline = prepare_ad(baseline, BACKEND, sib_args...; active = :θ)
    val, grad = ad_value_and_gradient(ad, sib_args...)
    val_b, grad_b = ad_value_and_gradient(ad_baseline, sib_args...)
    @test val ≈ val_b rtol = 1e-12
    @test _close(grad, grad_b; rtol = 1e-10)
end
