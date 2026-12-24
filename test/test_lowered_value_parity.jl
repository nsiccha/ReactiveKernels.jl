module LoweredValueParityTests
# Kernels whose value differed from Julia's, or that threw where Julia does
# not. Each kernel is compared with the same calculation in plain Julia.
using ReactiveKernels, MutatingFunctions, LogExpFunctions, LinearAlgebra, Test

# A Boolean mask in front of a partition selects entries; it holds no rows.
@kernel lvp_masked(x::Vector{Float64}, keep::Vector{Bool}, y::Vector{Float64},
                   subject::Vector{Int}, a::Float64) = begin
    mu = a .* x
    kept = mu[keep]
    ll = plate(kept, y) do m, yi
        -(yi - m)^2 / 2
    end
    return ll
end

# Rows that repeat in bound data are grouped; a declared local still holds the
# cells, not a count times a cell.
@kernel lvp_above(cut::Float64, x::Vector{Float64}) = begin
    over::Vector{Bool} = plate(x) do xi
        xi > cut
    end
    n = sum(over)
    return n
end
@kernel lvp_count(cut::Float64, x::Vector{Float64}) = begin
    over::Vector{Int} = plate(x) do xi
        xi > cut ? 2 : 1
    end
    n = sum(over)
    return n
end

@kernel lvp_zeroth(x::Float64) = begin
    y = exp(x)^0
    return y
end

# The batched row sum of a function that rejects zero.
lvp_checked_log(z) = z > 0 ? log(z) : throw(DomainError(z, "must be positive"))
@kernel lvp_logs(W::Matrix{Float64}, x::Vector{Vector{Float64}}) = begin
    out = plate(x) do v
        sum(lvp_checked_log, W * v)
    end
    total = sum(out)
    return total
end

@kernel lvp_energy(p::@NamedTuple{pos::Vector{Float64}, mom::Vector{Float64}}) = begin
    e::Float64 = sum(abs2, p.pos) + sum(abs2, p.mom)
    return e
end
@kernel lvp_mixed(p::Vector{Any}) = begin
    e::Float64 = sum(p[1])
    return e
end
@kernel lvp_tail(x::Vector{Float64}) = begin
    q = view(x, 2:3)
    e::Float64 = sum(q)
    return e
end
const LvpView = typeof(view([1.0], 1:1))
@kernel lvp_views(p::Tuple{LvpView,LvpView}) = begin
    e::Float64 = sum(p[1]) + sum(p[2])
    return e
end
@kernel lvp_ragged(rows::Vector{Vector{Float64}}) = begin
    e::Float64 = sum(sum, rows)
    return e
end
@kernel lvp_chain(x::Vector{Float64}) = begin
    a::Vector{Float64} = copy(x)
    b::Vector{Float64} = reverse(a)
    return b
end
@kernel lvp_cells(x::Vector{Float64}) = begin
    c::Vector{Float64} = plate(x) do xi
        2.0 * xi
    end
    return c
end

# A product inside the predictor, and `@.`: the likelihood stays finite as it
# does with a named predictor and explicit dots.
@kernel lvp_logistic_named(X::Matrix{Float64}, y::Vector{Float64}, a::Float64, b::Vector{Float64}) = begin
    eta = a .+ X * b
    p = logistic.(eta)
    ll = sum(y .* log.(p) .+ (1 .- y) .* log1p.(.-p))
    return ll
end
@kernel lvp_logistic_inline(X::Matrix{Float64}, y::Vector{Float64}, a::Float64, b::Vector{Float64}) = begin
    p = logistic.(a .+ X * b)
    ll = sum(y .* log.(p) .+ (1 .- y) .* log1p.(.-p))
    return ll
end
@kernel lvp_logistic_dot(X::Matrix{Float64}, y::Vector{Float64}, a::Float64, b::Vector{Float64}) = begin
    eta = a .+ X * b
    p = logistic.(eta)
    ll = sum(@. y * log(p) + (1 - y) * log1p(-p))
    return ll
end

@kernel lvp_reshaped(y::Vector{Float64}, g::Vector{Int}, v::Vector{Float64}) = begin
    Z = reshape(v, 4, 2)
    mu = Z[g, 1]
    ll = plate(y, mu) do yi, m
        -(yi - m)^2 / 2
    end
    return ll
end
@kernel lvp_shapes(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    cells = plate(A, B) do a, b
        shared = exp(a)
        shared * b + b^2
    end
    return sum(cells)
end
@kernel lvp_scaled(x::Float64, c::Float64) = begin
    y::Float64 = x * c
end

# Broadcasting collects these arguments: every cell has an element of its own.
@kernel lvp_enumerated(y::Vector{Float64}, x::Vector{Float64}) = begin
    cells = plate(y, enumerate(x)) do yi, ix
        i, xi = ix
        yi - i * xi
    end
    return cells
end
@kernel lvp_enumerated_first(y::Vector{Float64}, x::Vector{Float64}) = begin
    cells = plate(enumerate(x), y) do ix, yi
        i, xi = ix
        yi - i * xi
    end
    return sum(cells)
end
@kernel lvp_zipped(a::Vector{Float64}, b::Vector{Float64}) = begin
    cells = plate(zip(a, b)) do ab
        ab[1] * ab[2]
    end
    return sum(cells)
end

lvp_copyto_bytes(a, b) = (copyto!(a, b); @allocated copyto!(a, b))

@testset "a mask in front of a partition" begin
    x, y, subject = [1.0, 2.0, 3.0, 4.0], zeros(4), [1, 1, 2, 2]
    keep = fill(true, 4)
    plain(label) = (rows = findall(==(label), subject); sum(-(y[rows] .- (2.0 .* x)[keep][rows]) .^ 2 ./ 2))
    # A partition computes a value whole only when asked to (`locality`).
    @test_throws ReactiveKernels.PartitionLocalityError prepare(plate_partition(lvp_masked, :ll;
        by = :subject, index = :label); want = :partition_total)
    k = prepare(plate_partition(lvp_masked, :ll;
        by = :subject, index = :label, locality = :warn); want = :partition_total)
    @test k(x, keep, y, subject, 2.0, 1) == plain(1)
    @test k(x, keep, y, subject, 2.0, 2) == plain(2)
end

@testset "grouped rows and a declared element type" begin
    x = [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    @test prepare(lvp_above; bound = (; x))(0.5) === 6
    @test prepare(lvp_above; bound = (; x))(1.5) === 3
    @test prepare(lvp_count; bound = (; x))(1.5) === 9
end

@testset "a product in the predictor, and @." begin
    y = [1.0, 0.0, 1.0]
    for scale in (1.0, 40.0, 800.0)
        X, b = scale .* [1.0 0.5; -1.0 0.2; 0.9 0.1], [1.0, 0.5]
        want = prepare(lvp_logistic_named)(X, y, 0.1, b)
        @test isfinite(want)
        for k in (lvp_logistic_inline, lvp_logistic_dot)
            @test prepare(k)(X, y, 0.1, b) ≈ want rtol = 1e-14
            @test prepare_nonallocating(k, X, y, 0.1, b)(X, y, 0.1, b) ≈ want rtol = 1e-14
        end
    end
end

@testset "a batched plate reduces from its first cell" begin
    x = [-2.0, -3.0, -0.5]
    for (op, f) in ((:+, +), (:*, *), (:max, max), (:min, min))
        k = plate(lvp_scaled; have = (:x, :c), want = :y, batched = :x, reduce = op)
        @test k(x, 2.0) == reduce(f, 2 .* x)
    end
    product = plate(lvp_scaled; have = (:x, :c), want = :y, batched = :x, reduce = :*)
    @test product(Float64[], 2.0) == 1.0
    largest = plate(lvp_scaled; have = (:x, :c), want = :y, batched = :x, reduce = :max)
    @test_throws Union{ArgumentError,MethodError} largest(Float64[], 2.0)
end

@testset "a reshape one cell reads checks its length" begin
    k = prepare(plate_cell(lvp_reshaped, :ll; index = :i); want = :ll_cell)
    y, g = [0.5, 1.5], [2, 4]
    @test k(y, g, collect(1.0:8.0), 2) ≈ -(1.5 - 4.0)^2 / 2
    @test_throws DimensionMismatch k(y, g, collect(1.0:10.0), 2)
end

@testset "matrices of different shapes in one plate" begin
    k = prepare(lvp_shapes)
    for (A, B) in ((rand(3, 4), rand(3, 4)), (rand(1, 4), rand(3, 4)), (rand(3, 1), rand(1, 4)))
        @test k(A, B) ≈ sum(exp.(A) .* B .+ B .^ 2) rtol = 1e-12
    end
end

@testset "a plate over an iterator" begin
    x, y = [1.0, 1.0, 2.0], [1.0, 2.0, 3.0]
    @test prepare(lvp_enumerated)(y, x) == [0.0, 0.0, -3.0]
    @test prepare(lvp_enumerated_first)(y, x) == -3.0
    @test prepare(lvp_zipped)(x, y) == dot(x, y)
    @test prepare_nonallocating(lvp_zipped, x, y)(x, y) == dot(x, y)
end

@testset "the power 0 of an exponential" begin
    for x in (NaN, Inf, -Inf, 0.0, 800.0)
        @test prepare(lvp_zeroth)(x) === exp(x)^0
    end
end

@testset "a batched sum calls its function on the entries only" begin
    W = [1.0 2.0; 0.5 0.25; 3.0 1.0]
    for n in (1, 15, 16, 40)
        x = [[1.0 + i, 0.5 * i] for i in 1:n]
        @test prepare(lvp_logs)(W, x) ≈ sum(sum(log, W * v) for v in x) rtol = 1e-14
    end
    @test ReactiveKernels._plate_batch_row_sums(v -> v == 0 ? error("0 is no entry") : v, zeros(0, 3)) == Float64[]
end

@testset "instances of a reactive program share no array" begin
    for make in (prepare_reactive, prepare_reactive_nonallocating)
        state = make(lvp_energy)((pos = [1.0], mom = [2.0]))
        @test get!(state, lvp_energy.e) == 5.0
        other = copy(state)
        mutate!(q -> (q.pos[1] = 9.0), other, lvp_energy.p)
        @test get!(state, lvp_energy.p).pos == [1.0]
        @test get!(other, lvp_energy.e) == 85.0
        copyto!(other, state)
        mutate!(q -> (q.mom[1] = 7.0), other, lvp_energy.p)
        @test get!(state, lvp_energy.p).mom == [2.0]
        @test lvp_copyto_bytes(other, state) == 0

        rows = make(lvp_ragged)([[1.0, 2.0], [3.0]])
        other = copy(rows)
        mutate!(q -> (q[2][1] = 10.0), other, lvp_ragged.rows)
        @test get!(rows, lvp_ragged.rows) == [[1.0, 2.0], [3.0]]
        @test get!(other, lvp_ragged.e) == 13.0

        # A value that holds one array twice.
        program = make(lvp_energy)
        twice = program(NamedTuple{(:pos, :mom)}(Tuple(fill([0.0], 2))))
        copyto!(twice, program((pos = [1.0], mom = [2.0])))
        @test get!(twice, lvp_energy.p) == (pos = [1.0], mom = [2.0])
        program = make(lvp_ragged)
        filled = program(fill([0.0, 0.0], 3))
        copyto!(filled, program([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))
        @test get!(filled, lvp_ragged.rows) == [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]

        # In an array of anything, only the arrays are copied.
        mixed = make(lvp_mixed)(Any[[1.0, 2.0], Base])
        other = copy(mixed)
        mutate!(q -> (q[1][1] = 10.0), other, lvp_mixed.p)
        @test (get!(mixed, lvp_mixed.e), get!(other, lvp_mixed.e)) == (3.0, 12.0)
        @test get!(other, lvp_mixed.p)[2] === Base

        # Views keep their type, in a copy, a checkpoint and a frozen value.
        x = [1.0, 2.0, 3.0]
        views = make(lvp_views)((view(x, 1:2), view(x, 2:3)))
        other = copy(views)
        x[2] = 5.0
        @test get!(other, lvp_views.p) == ([1.0, 2.0], [2.0, 3.0])
        @test get!(other, lvp_views.e) == 8.0
        @test copyto!(views, other) === views
        @test get!(views, lvp_views.p) == ([1.0, 2.0], [2.0, 3.0]) && x == [1.0, 5.0, 3.0]

        # A computed view, in a copy and a checkpoint.
        state = make(lvp_tail)([1.0, 2.0, 3.0])
        @test get!(state, lvp_tail.e) == 5.0
        other, saved = copy(state), checkpoint(state, (lvp_tail.q,))
        mutate!(v -> (v[2] = 9.0), state, lvp_tail.x)
        @test get!(state, lvp_tail.e) == 12.0
        @test get!(other, lvp_tail.e) == 5.0
        @test only(values(saved)) == [2.0, 3.0]
        mutate!(v -> (v[3] = 4.0), other, lvp_tail.x)
        @test get!(other, lvp_tail.e) == 6.0
    end
end

# A dotted call takes a keyword after a comma too.
@kernel lvp_rounded(x::Vector{Float64}) = begin
    y = round.(x, digits = 2)
end
@kernel lvp_rounded_more(x::Vector{Float64}, k::Int) = begin
    y = round.(2 .* x, RoundDown, digits = k; base = 10) .+ 1.0
end
@testset "keywords of a dotted call" begin
    x = [0.123456, -4.5678, 9.999]
    for k in (prepare(lvp_rounded), prepare_nonallocating(lvp_rounded, x))
        @test k(x) == round.(x, digits = 2)
    end
    for k in (prepare(lvp_rounded_more), prepare_nonallocating(lvp_rounded_more, x, 1))
        @test k(x, 1) == round.(2 .* x, RoundDown, digits = 1; base = 10) .+ 1.0
    end
end

@testset "a checkpoint keeps its values" begin
    state = prepare_reactive_nonallocating(lvp_chain)([1.0, 2.0, 3.0])
    get!(state, lvp_chain.b)
    saved = checkpoint(state, (lvp_chain.a,))
    set!(state, lvp_chain.x, [7.0, 8.0, 9.0])
    @test get!(state, lvp_chain.b) == [9.0, 8.0, 7.0]
    @test only(values(saved)) == [1.0, 2.0, 3.0]
    # An installed value is not overwritten once the slot is unfrozen.
    installed = [4.0, 5.0, 6.0]
    freeze!(state, lvp_chain.a, installed)
    @test get!(state, lvp_chain.b) == [6.0, 5.0, 4.0]
    unfreeze!(state, lvp_chain.a)
    @test get!(state, lvp_chain.b) == [9.0, 8.0, 7.0]
    @test installed == [4.0, 5.0, 6.0]
end

@testset "a mask in touch! marks the elements it selects" begin
    x = [1.0, 2.0, 3.0]
    state = prepare_reactive(lvp_cells)(x)
    @test get!(state, lvp_cells.c) == [2.0, 4.0, 6.0]
    held = get!(state, lvp_cells.x)
    held[1], held[3] = 10.0, 30.0
    touch!(state, lvp_cells.x, [true, false, true])
    @test get!(state, lvp_cells.c) == [20.0, 4.0, 60.0]
    @test_throws BoundsError touch!(state, lvp_cells.x, [true, false])
    @test_throws ArgumentError touch!(state, lvp_cells.x, true)
end
end
