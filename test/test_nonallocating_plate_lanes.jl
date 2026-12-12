using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

# A plate computed in every cell of another plate, or inside a prepared kernel
# a cell calls, fills a buffer the non-allocating kernel owns (a plate lane)
# instead of allocating its output in every cell.
module PlateLaneFixture
using ReactiveKernels
using ReactiveKernels: LogExpFunctions

# The weighted log-sum-exp of one score per column.
@kernel lane_fold(scores::Vector{Float64}, weights::Vector{Float64}) = begin
    log_weights = log.(weights)
    weighted = plate(scores, log_weights) do score, log_weight
        log_weight + score
    end
    return LogExpFunctions.logsumexp(weighted)
end
# A law over one cell's rows: each column of `logits` scores the rows'
# Bernoulli outcomes, and the column scores, a vector with one entry per
# weight, are folded with the weights.
@kernel lane_law(observed::Vector{Bool}, logits::Matrix{Float64},
                 weights::Vector{Float64}) = begin
    checked = size(logits, 2) == length(weights) ? logits :
        throw(DimensionMismatch("one weight per column"))
    scores = plate(1:length(weights)) do k
        rows = plate(1:length(observed)) do i
            x = checked[i, k]
            observed[i] * x - LogExpFunctions.log1pexp(x)
        end
        sum(rows)
    end
    return lane_fold(scores, weights)
end
# Every cell builds a vector and an `hcat` of it, and calls the law on them.
@kernel lane_cells(u::Vector{Float64}, histories, lags, offsets) = begin
    weights = [u[1], 1 - u[1]]
    terms = plate(histories, lags, offsets) do observed, lag, offset
        eta = u[2] .+ u[3] .* lag
        lane_law(observed, hcat(eta, offset), weights)
    end
    total = sum(terms)
end
# A plate inside the cell, read whole by two readers.
@kernel lane_inner(u::Vector{Float64}, rows) = begin
    terms = plate(rows) do row
        scaled = plate(row) do x
            u[1] * x + u[2]
        end
        LogExpFunctions.logsumexp(scaled) - sum(scaled)
    end
    total = sum(terms)
end

# An opaque consumer may keep an intermediate, including through a view.
hold(x) = (x, view(x, :))
@kernel lane_escaping(u::Vector{Float64}, rows) = begin
    held = plate(rows) do row
        scaled = plate(row) do x
            u[1] * x + u[2]
        end
        hold(scaled)
    end
end

@kernel lane_row(u::Vector{Float64}, row::Vector{Float64}) = begin
    scaled = plate(row) do x
        u[1] * x + u[2]
    end
    total = LogExpFunctions.logsumexp(scaled) - sum(scaled)
end
@kernel lane_guarded(u::Vector{Float64}, rows) = begin
    terms = plate(rows) do row
        isempty(row) ? 0.0 : lane_row(u, row)
    end
    total = sum(terms)
end

@kernel lane_scores(rates, ys) = begin
    terms = plate(rates, ys) do rate, y
        sum(y .* log.(rate) .- rate)
    end
    total = sum(terms)
end
@kernel lane_squares(u, rows) = begin
    terms = plate(rows) do row
        sum((row .* u[1] .+ u[2]) .^ 2)
    end
    total = sum(terms)
end

end

const PL = PlateLaneFixture
const PL_BACKEND = AutoEnzyme(mode=Enzyme.Reverse)

pl_log1pexp(x) = PL.LogExpFunctions.log1pexp(x)
function pl_cells_reference(u, histories, lags, offsets)
    w = (u[1], 1 - u[1])
    total = 0.0
    for (observed, lag, offset) in zip(histories, lags, offsets)
        scores = (0.0, 0.0)
        for i in eachindex(observed)
            x1, x2 = u[2] + u[3] * lag[i], offset[i]
            scores = (scores[1] + observed[i] * x1 - pl_log1pexp(x1),
                      scores[2] + observed[i] * x2 - pl_log1pexp(x2))
        end
        total += PL.LogExpFunctions.logsumexp((log(w[1]) + scores[1], log(w[2]) + scores[2]))
    end
    total
end
pl_inner_reference(u, rows) = sum(rows; init = 0.0) do row
    scaled = u[1] .* row .+ u[2]
    PL.LogExpFunctions.logsumexp(scaled) - sum(scaled)
end
function pl_cells_data(lengths)
    histories = [[isodd(i + t) for t in 1:n] for (i, n) in enumerate(lengths)]
    lags = [Float64[t == 1 ? 0 : h[t - 1] for t in eachindex(h)] for h in histories]
    offsets = [collect(range(-1.5; step = 0.4, length = n)) for n in lengths]
    histories, lags, offsets
end
pl_rows(lengths) = [collect(range(-0.4; step = 0.3, length = n)) for n in lengths]
function pl_bytes(k, args::Vararg{Any,N}) where {N}
    for _ in 1:2
        k(args...)
    end
    @allocated k(args...)
end
pl_plate_lanes(k) = count(op -> op isa ReactiveKernels._NonallocPlateLane, k.callables)

@testset "a law's column scores, computed in every cell, fill a kernel-owned buffer" begin
    u = [0.3, -0.2, 0.8]
    for lengths in ([5, 5, 5, 5, 5, 5, 5], [3, 0, 5, 3, 1], Int[])
        data = pl_cells_data(lengths)
        originals = deepcopy((u, data))
        ordinary = prepare(PL.lane_cells; have = (:u, :histories, :lags, :offsets),
                           want = :total)
        k = prepare_nonallocating(ordinary, u, data...)
        for point in (u, [0.6, 0.4, -0.5], u)
            @test k(point, data...) ≈ pl_cells_reference(point, data...)
            @test k(point, data...) ≈ ordinary(point, data...)
        end
        # The scores have one entry per weight in every cell, ragged or not.
        @test pl_bytes(k, u, data...) == 0

        ad = prepare_ad(k, PL_BACKEND, u, data...; active = :u)
        plain = prepare_ad(ordinary, PL_BACKEND, u, data...; active = :u)
        g, refg = similar(u), similar(u)
        for point in (u, [0.6, 0.4, -0.5])
            # A primal call between gradients changes nothing they read.
            k(point .+ 0.05, data...)
            value, _ = ad_value_and_gradient!(ad, g, point, data...)
            refvalue, _ = ad_value_and_gradient!(plain, refg, point, data...)
            @test value ≈ refvalue ≈ pl_cells_reference(point, data...)
            @test g ≈ refg
        end
        @test (u, data) == originals
    end
end

@testset "a plate read whole inside every cell fills a kernel-owned buffer" begin
    u = [0.7, -0.3]
    for lengths in ([4, 4, 4, 4], [2, 1, 5, 2, 3], Int[])
        rows = pl_rows(lengths)
        ordinary = prepare(PL.lane_inner; have = (:u, :rows), want = :total)
        k = prepare_nonallocating(ordinary, u, rows)
        isempty(lengths) || @test pl_plate_lanes(k) == 1
        other = prepare_nonallocating(ordinary, u, rows)
        k(u, rows)
        other(u, rows)
        for i in eachindex(k.callables)
            k.callables[i] isa ReactiveKernels._NonallocPlateLane || continue
            @test k.caches[i] !== other.caches[i]
            k.caches[i][] === nothing || @test k.caches[i][] !== other.caches[i][]
        end
        for point in (u, [-0.4, 0.9], u)
            @test k(point, rows) ≈ pl_inner_reference(point, rows)
            @test k(point, rows) ≈ ordinary(point, rows)
        end
        # Cells of one length reuse one buffer; a cell of another length
        # replaces it, as a lane does.
        length(unique(lengths)) <= 1 && @test pl_bytes(k, u, rows) == 0
        ad = prepare_ad(k, PL_BACKEND, u, rows; active = :u)
        plain = prepare_ad(ordinary, PL_BACKEND, u, rows; active = :u)
        g, refg = similar(u), similar(u)
        value, _ = ad_value_and_gradient!(ad, g, u, rows)
        refvalue, _ = ad_value_and_gradient!(plain, refg, u, rows)
        @test value ≈ refvalue ≈ pl_inner_reference(u, rows)
        @test g ≈ refg
        changed = pl_rows([3, 5, 1])
        @test k(u, changed) ≈ ordinary(u, changed)
        @test k(u, rows) ≈ ordinary(u, rows)
    end
end

@testset "a retained cell result takes its intermediate buffer" begin
    u = [0.7, -0.3]
    rows = [[1.0, 2.0], [3.0, 4.0], Float64[], [-2.0, 5.0]]
    ordinary = prepare(PL.lane_escaping; have = (:u, :rows), want = :held)
    k = prepare_nonallocating(ordinary, u, rows)
    for point in (u, [-0.4, 0.9], u)
        result = k(point, rows)
        @test result == ordinary(point, rows)
        for i in eachindex(rows), j in eachindex(rows)
            i == j && continue
            @test !Base.mightalias(result[i][1], result[j][1])
            @test !Base.mightalias(result[i][2], result[j][1])
        end
    end
end

function pl_body_size(node)
    node isa ReactiveKernels._PlateProgram && return pl_body_size(node.ast)
    node isa Expr || return (0, 0)
    loops, nodes = node.head === :for ? 1 : 0, 1
    for arg in node.args
        l, n = pl_body_size(arg)
        loops += l
        nodes += n
    end
    loops, nodes
end

@testset "runtime extents retain the same plate bodies" begin
    u = [0.7, -0.3]
    ordinary = prepare(PL.lane_inner; have = (:u, :rows), want = :total)
    small = prepare_nonallocating(ordinary, u, pl_rows([3, 3]))
    large = prepare_nonallocating(ordinary, u, pl_rows(fill(37, 19)))
    small_size = pl_body_size(ReactiveKernels.code_expr(small))
    @test first(small_size) > 0
    @test small_size == pl_body_size(ReactiveKernels.code_expr(large))
end

@testset "a scalar plate sum reuses the filled prefix and keeps vector sum order" begin
    ordinary = prepare(PL.lane_scores; have = (:rates, :ys), want = :total)
    for T in (Float32, Float64)
        small = ([T[2, 3]], [T[1, 2]])
        k = prepare_nonallocating(ordinary, small...)
        # Cancellation across Base's pairwise reduction boundary distinguishes
        # the vector sum from a left fold over the broadcast.
        n = 4097
        y = zeros(T, n)
        y[1], y[end] = T(1e19), -T(1e19)
        long = ([fill(T(2), n)], [y])
        ragged = ([fill(T(3), 295), T[], T[4]], [T[2], T[], T[1, 2, 3]])
        for args in (small, long, ragged, reverse.(ragged), small)
            saved = deepcopy(args)
            expected = sum([sum(b .* log.(a) .- a) for (a, b) in zip(args...)])
            @test k(args...) === ordinary(args...) === expected
            @test pl_bytes(k, args...) == 0
            @test args == saved
        end
        @test k(Vector{T}[], Vector{T}[]) == zero(T)
        @test_throws DimensionMismatch k([T[1, 2]], [T[1, 2, 3]])
        # Match the exception the native broadcast raises for this element type.
        negative = T[1, -2]
        native_error = try
            log.(negative)
        catch err
            err
        end
        @test_throws native_error k([negative], [T[1, 2]])
        @test k(small...) === ordinary(small...)
        large = prepare_nonallocating(ordinary, ragged...)
        structure = pl_body_size(code_expr(k))
        @test first(structure) > 0
        @test structure == pl_body_size(code_expr(large))
    end
end

function pl_gradient_bytes(ad, g, u, rows)
    ad_value_and_gradient!(ad, g, u, rows)
    @allocated ad_value_and_gradient!(ad, g, u, rows)
end

@testset "strict reverse through scalar plate sums with unequal cell lengths" begin
    ordinary = prepare(PL.lane_squares; have = (:u, :rows), want = :total)
    u, rows = [0.7, -0.3], pl_rows([295, 0, 7, 1])
    k = prepare_nonallocating(ordinary, u, rows)
    ad = prepare_ad(k, PL_BACKEND, u, rows; active = :u, type_stability = :error,
                    type_stability_level = :all)
    plain = prepare_ad(ordinary, PL_BACKEND, u, rows; active = :u)
    g, refg = similar(u), similar(u)
    for (point, data) in ((u, rows), ([-0.4, 0.9], pl_rows([4, 19, 0])), (u, rows))
        saved = deepcopy((point, data))
        k(point .+ 0.05, data)
        value, _ = ad_value_and_gradient!(ad, g, point, data)
        refvalue, _ = ad_value_and_gradient!(plain, refg, point, data)
        @test value ≈ refvalue ≈ sum(sum((x .* point[1] .+ point[2]) .^ 2) for x in data)
        @test g ≈ refg
        @test pl_bytes(k, point, data) == 0
        @test pl_gradient_bytes(ad, g, point, data) == 0
        @test (point, data) == saved
    end
end

@testset "an embedded prepared kernel retains its source passes" begin
    u = [0.7, -0.3]
    rows = pl_rows([3, 3])
    function shift_return(node)
        node isa Expr || return node
        node.head === :return && return Expr(:return, :($(node.args[1]) + 17.0))
        Expr(node.head, map(shift_return, node.args)...)
    end
    for passes in ((), (shift_return,))
        inner = prepare(PL.lane_inner; have = (:u, :rows), want = :total, passes)
        graph = Graph()
        position = value!(graph, :u, Vector{Float64})
        data = value!(graph, :rows, typeof(rows))
        total = value!(graph, :total, Float64)
        add!(graph, (position, data) => total, inner)
        ordinary = prepare(graph; have = (position, data), want = total)
        cached = prepare_nonallocating(graph, u, rows;
                                      have = (position, data), want = total)
        @test ordinary(u, rows) ≈ pl_inner_reference(u, rows) + (isempty(passes) ? 0 : 17)
        @test cached(u, rows) ≈ ordinary(u, rows)
        if isempty(passes)
            @test pl_plate_lanes(cached) == 1
            @test pl_bytes(cached, u, rows) == 0
        end
    end
end

@testset "inactive cells do not enter their buffered plate" begin
    ordinary = prepare(PL.lane_guarded; have = (:u, :rows), want = :total)
    u = [0.7, -0.3]
    rows = [Float64[], [0.2, 0.5], Float64[], [-0.8]]
    k = prepare_nonallocating(ordinary, u, rows)
    @test k(u, rows) ≈ ordinary(u, rows)
    # The untaken arm would read u[2], which does not exist in this call.
    inactive_u, inactive_rows = [0.7], [Float64[], Float64[]]
    @test k(inactive_u, inactive_rows) == ordinary(inactive_u, inactive_rows) == 0.0
    ad = prepare_ad(k, PL_BACKEND, inactive_u, inactive_rows; active = :u)
    g = similar(inactive_u)
    value, _ = ad_value_and_gradient!(ad, g, inactive_u, inactive_rows)
    @test value == 0.0
    @test g == [0.0]
end
