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

struct Keeper
    kept::Vector{Float64}
end
# Cells that return records of eight fields: one holds its intermediate, one
# only its row, while two readers keep the intermediate in a buffer. RK 0.2.82
# refused them with `type_stability = :error` from five and seven fields.
@kernel lane_records(u::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    held = plate(rows) do row
        scaled = plate(row) do x
            u[1] * x + u[2]
        end
        (; a = sum(scaled), row, b = 3 * sum(scaled), again = row, c = 5 * sum(scaled),
           more = row, d = 7 * sum(scaled), scaled)
    end
end
@kernel lane_row_records(u::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    held = plate(rows) do row
        scaled = plate(row) do x
            u[1] * x + u[2]
        end
        (; a = sum(scaled), row, b = 3 * sum(scaled), again = row, c = 5 * sum(scaled),
           more = row, d = 7 * sum(scaled),
           spread = LogExpFunctions.logsumexp(scaled) - sum(scaled))
    end
end
# A loss over such records, for the gradient.
pl_weigh(cells) = sum(cell.a + sum(abs2, cell.scaled) for cell in cells)
@kernel lane_record_loss(u::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    held = plate(rows) do row
        scaled = plate(row) do x
            u[1] * x + u[2]
        end
        (; a = sum(scaled), row, b = 3 * sum(scaled), again = row, c = 5 * sum(scaled),
           more = row, d = 7 * sum(scaled), scaled)
    end
    loss = pl_weigh(held)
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

@kernel lane_paired(u::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    a = u[1]
    terms = plate(rows) do row
        f = a .* row
        h = a .* row .+ row
        mu = sum(f) + sum(h)
        mu * mu
    end
    total = sum(terms)
end
@kernel lane_combined(u, rows, offsets) = begin
    a = u[1]
    terms = plate(rows, offsets) do row, offset
        f = a .* row
        h = a .* offset
        abs2(sum(f) + sum(abs2, h))
    end
    total = sum(terms)
end
@kernel lane_nested_sums(u, rows) = begin
    a = u[1]
    terms = plate(rows) do row
        z = plate(row) do x
            x * x
        end
        f = a .* row
        h = a .* row .+ row
        abs2(sum(z) + sum(f) + sum(h))
    end
    total = sum(terms)
end
read_dense(v::Vector) = first(v)
@kernel lane_other_reader(u, rows) = begin
    terms = plate(rows) do row
        f = u[1] .* row
        sum(f) + read_dense(f)
    end
    total = sum(terms)
end

# A cell sums a selection of a vector it computes: the selection, and the
# vector it reads, are read by that sum alone.
@kernel lane_selection(q::Vector{Float64}, x::Vector{Vector{Float64}},
                       indices::Vector{Vector{Int}}) = begin
    terms = plate(x, indices) do row, ids
        calibrated = clamp.(q .* row, -1.0, 1.0)
        readings = calibrated[ids]
        sum(abs2, readings)
    end
    total = sum(terms)
end
@kernel lane_selection_total(q, x, indices) = begin
    terms = plate(x, indices) do row, ids
        scaled = q .* row
        picked = scaled[ids]
        sum(picked)
    end
    total = sum(terms)
end
# The computed vector summed whole, and a selection of a cell's own row.
@kernel lane_named_squares(q, x) = begin
    terms = plate(x) do row
        calibrated = clamp.(q .* row, -1.0, 1.0)
        sum(abs2, calibrated)
    end
    total = sum(terms)
end
@kernel lane_row_selection(x, indices) = begin
    terms = plate(x, indices) do row, ids
        readings = row[ids]
        sum(abs2, readings)
    end
    total = sum(terms)
end
# An author's own sums for their own functions and a `Vector`. They ask how long
# it is, which a longer array would answer wrongly.
halved(x) = x / 2
Base.sum(::typeof(halved), x::Vector{Float64}) = 1000.0 + length(x)
thirds(x) = x / 3
Base.mapreduce(::typeof(thirds), ::typeof(Base.add_sum), x::Vector{Float64}) = 2000.0 + length(x)
@kernel lane_own_sums(x, indices, a) = begin
    cells = plate(x, indices) do row, ids
        shifted = row .- a
        scaled = row .* a
        picked = row[ids]
        chosen = shifted[ids]
        (sum(halved, shifted), sum(thirds, scaled), sum(halved, picked), sum(thirds, chosen))
    end
    return cells
end
# Sums without such a method beside one with it, and the same for functions that are
# named with their module.
@kernel lane_mixed_sums(x, a) = begin
    cells = plate(x) do row
        shifted = row .- a
        (sum(shifted), sum(abs2, shifted), sum(Float32, shifted), sum(halved, shifted))
    end
    return cells
end
module Far
twice(x) = 2x
tenths(x) = x / 10
Base.sum(::typeof(tenths), x::Vector{Float64}) = 3000.0 + length(x)
end
@kernel lane_far_sums(x, a) = begin
    cells = plate(x) do row
        shifted = row .- a
        (sum(Base.abs2, shifted), sum(Far.twice, shifted), sum(Base.Fix1(*, 2.0), shifted), sum(Far.tenths, shifted))
    end
    return cells
end
# A matrix row: the borrowed row is strided, its copy is not.
@kernel lane_matrix_rows(M, rows) = begin
    terms = plate(rows) do i
        r = M[i, :]
        sum(abs2, r)
    end
    total = sum(terms)
end
# A sum with keywords is called as authored.
@kernel lane_selection_init(q, x, indices) = begin
    terms = plate(x, indices) do row, ids
        calibrated = clamp.(q .* row, -1.0, 1.0)
        readings = calibrated[ids]
        sum(abs2, readings; init = 0.0)
    end
    total = sum(terms)
end
# A selection another call also reads stays the dense copy it was.
@kernel lane_selection_shared(q, x, indices) = begin
    terms = plate(x, indices) do row, ids
        calibrated = clamp.(q .* row, -1.0, 1.0)
        readings = calibrated[ids]
        s = sum(abs2, readings)
        s + maximum(readings)
    end
    total = sum(terms)
end

end

const PL = PlateLaneFixture
const PL_BACKEND = AutoEnzyme(mode=Enzyme.Reverse)
# Registered Enzyme (0.13.230) allocates on every call of the gradients checked
# for it below, with Julia's default flags too. It refuses two others, with
# `EnzymeRuntimeActivityError` and `EnzymeMutabilityException`. Enzyme's repair
# line `dogfood` with its own native library does neither.
const PL_ENZYME_REPAIRED = isdefined(Enzyme, :dogfood_libenzyme) &&
    Enzyme.dogfood_libenzyme().matches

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

# The check whether a cell's record holds its intermediate's buffer is RK's own
# code, so over concretely typed inputs it adds no untyped value and no call
# dispatched at run time (snag plate-cell-recor-79de1e13).
@testset "a strict preparation accepts cells that return records of arrays" begin
    u = [0.7, -0.3]
    rows = [[1.0, 2.0], [3.0, 4.0], Float64[], [-2.0, 5.0]]
    for spec in (PL.lane_records, PL.lane_row_records)
        ordinary = prepare(spec; have = (:u, :rows), want = :held)
        k = prepare_nonallocating(spec, u, rows; have = (:u, :rows), want = :held,
                                  type_stability = :error)
        @test pl_plate_lanes(k) == 1
        @test occursin("_lane_release!", string(ReactiveKernels.code_expr(k)))
        lane = findfirst(op -> op isa ReactiveKernels._NonallocPlateLane, k.callables)
        for point in (u, [-0.4, 0.9], u)
            result = k(point, rows)
            @test result == ordinary(point, rows)
            if spec === PL.lane_records
                # Each cell's record takes its buffer, so no two share one.
                @test !any(Base.mightalias(result[i].scaled, result[j].scaled)
                           for i in eachindex(rows) for j in 1:i-1)
            else
                # A record that holds only its row leaves the buffer in its slot.
                @test k.caches[lane][] isa Vector{Float64}
            end
        end
    end
    ordinary = prepare(PL.lane_record_loss; have = (:u, :rows), want = :loss)
    k = prepare_nonallocating(PL.lane_record_loss, u, rows; have = (:u, :rows),
                              want = :loss, type_stability = :error)
    ad = prepare_ad(k, PL_BACKEND, u, rows; active = :u)
    plain = prepare_ad(ordinary, PL_BACKEND, u, rows; active = :u)
    g, refg = similar(u), similar(u)
    PL_ENZYME_REPAIRED || @test_skip false
    for point in (PL_ENZYME_REPAIRED ? (u, [-0.4, 0.9]) : ())
        k(point .+ 0.05, rows)
        value, _ = ad_value_and_gradient!(ad, g, point, rows)
        refvalue, _ = ad_value_and_gradient!(plain, refg, point, rows)
        @test value ≈ refvalue ≈ ordinary(point, rows)
        @test g ≈ refg
    end
    # The check alone, over every shape of result and buffer.
    release! = ReactiveKernels._lane_release!
    audited(result, slot) = isempty(ReactiveKernels._code_findings(release!,
        Tuple{typeof(result),typeof(slot)}))
    release_bytes(result, slot) = (release!(result, slot); @allocated release!(result, slot))
    typed(buffer) = Base.RefValue{Union{Nothing,typeof(buffer)}}(buffer)
    for buffer in ([1.0, 2.0], rand(2, 2), [1, 2], (; a = [1.0], b = [1, 2])),
        apart in ((; total = 1.0, row = [1.0]), ([1.0], (; m = rand(2, 2), none = nothing)),
                  [[1.0]], view([1.0], 1:1), Union{}[], Union{Nothing,Vector{Float64}}[nothing, [1.0]])
        slot = typed(buffer)
        @test audited(apart, slot) && release_bytes(apart, slot) == 0
        @test release!(apart, slot) === apart && slot[] === buffer
        array = buffer isa NamedTuple ? buffer.b : buffer
        for held in (array, (; apart, array), (1, (; c = [view(array, 1:1)])))
            slot = typed(buffer)
            @test audited(held, slot)
            @test release!(held, slot) === held && slot[] === nothing
        end
    end
    # A value the check cannot see into may hold the buffer.
    for opaque in (PL.Keeper([1.0]), (; total = 1.0, kept = PL.Keeper([1.0])), [PL.Keeper([1.0])])
        slot = typed([1.0, 2.0])
        @test audited(opaque, slot)
        @test release!(opaque, slot) === opaque && slot[] === nothing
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
        @test pl_gradient_bytes(ad, g, point, data) == 0 skip = !PL_ENZYME_REPAIRED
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
    if PL_ENZYME_REPAIRED
        value, _ = ad_value_and_gradient!(ad, g, inactive_u, inactive_rows)
        @test value == 0.0
        @test g == [0.0]
    else
        @test_skip false
    end
end

# Snag composed-selecti-909227f3: a cell's sum of a selection of a vector the
# cell computes selected a fresh array in every cell (`_cell_array_select`),
# three in every cell of a reverse gradient.
pl_calibrated(q, row) = clamp.(q .* row, -1.0, 1.0)
pl_selection(q, x, I) = sum([sum(abs2, pl_calibrated(q, r)[i]) for (r, i) in zip(x, I)])
function pl_selection_gradient(q, x, I)
    g = zero(q)
    for (r, ids) in zip(x, I), j in ids
        z = q[j] * r[j]
        abs(z) < 1 && (g[j] += 2z * r[j])
    end
    g
end
# Some entries reach past the clamp; selections repeat positions, and their
# lengths vary from cell to cell, empty ones included.
function pl_selection_data(m, lengths)
    q = [0.9 * sin(0.37j) + 0.1 for j in 1:m]
    x = [[2 * sin(0.07i + 0.12j) for j in 1:m] for i in eachindex(lengths)]
    indices = [[mod1(3k + i, m) for k in 1:n] for (i, n) in enumerate(lengths)]
    q, x, indices
end
function pl_ad_bytes(ad, g, args::Vararg{Any,N}) where {N}
    for _ in 1:2
        ad_value_and_gradient!(ad, g, args...)
    end
    @allocated ad_value_and_gradient!(ad, g, args...)
end

function pl_check_sums(k, ad, args::Vararg{Any,N}) where {N}
    g = fill(NaN, length(first(args)))
    value, dest = ad_value_and_gradient!(ad, g, args...)
    @test dest === g
    @test value ≈ k(args...)
    @test pl_bytes(k, args...) == 0
    @test pl_ad_bytes(ad, g, args...) == 0 skip = !PL_ENZYME_REPAIRED
    @test (@allocations k(args...)) == 0
    @test (@allocations ad_value_and_gradient!(ad, g, args...)) == 0 skip = !PL_ENZYME_REPAIRED
    value, only(g)
end

@testset "two sums inside one cell expression reuse independent prefixes" begin
    rows = [collect(1.0:n) for n in (2, 4, 1)]
    saved = deepcopy(rows)
    ordinary = prepare(PL.lane_paired; bound = (; rows), want = :total)
    k = prepare_nonallocating(ordinary, [0.3])
    ad = prepare_ad(k, PL_BACKEND, [0.3]; active = :u, type_stability = :error,
                    type_stability_level = :all)
    factor = sum(r -> sum(r)^2, rows)
    for a in (0.3, -0.4, 0.3)
        value, derivative = pl_check_sums(k, ad, [a])
        @test value ≈ factor * (2a + 1)^2
        @test derivative ≈ 4factor * (2a + 1)
        @test rows == saved
    end
    buffers = [k.caches[i][] for i in eachindex(k.callables)
               if k.callables[i] isa ReactiveKernels._NonallocPlateLane]
    @test length.(buffers) == [4, 4]
    @test !Base.mightalias(buffers...)
    @test all(!Base.mightalias(b, row) for b in buffers, row in rows)

    # A nested plate embeds the whole cell, as does a checked fallback.
    point = [0.3]
    k = prepare_nonallocating(PL.lane_nested_sums, point, rows;
                              have = (:u, :rows), want = :total)
    ad = prepare_ad(k, PL_BACKEND, point, rows; active = :u)
    value, derivative = pl_check_sums(k, ad, point, rows)
    means = [sum(abs2, r) + (2only(point) + 1) * sum(r) for r in rows]
    @test value ≈ sum(abs2, means)
    @test derivative ≈ 4sum(means .* sum.(rows))

    # A second argument can span the plate or broadcast a singleton. Exercise
    # both loops on one preparation, including growth and shorter refills.
    ordinary = prepare(PL.lane_combined; have = (:u, :rows, :offsets), want = :total)
    small = ([0.7], rows, pl_rows([4, 0, 3]))
    large = ([-0.4], pl_rows([0, 17, 1, 1024, 5]), [[0.5, 0.25]])
    k = prepare_nonallocating(ordinary, small...)
    ad = prepare_ad(k, PL_BACKEND, small...; active = :u)
    plain = prepare_ad(ordinary, PL_BACKEND, small...; active = :u)
    for args in (small, large, small)
        before = deepcopy(args)
        value, derivative = pl_check_sums(k, ad, args...)
        refvalue, refg = ad_value_and_gradient!(plain, zeros(1), args...)
        @test value ≈ refvalue
        @test derivative ≈ only(refg)
        @test args == before
    end
    shape = pl_body_size(code_expr(k))
    @test first(shape) > 0
    @test shape == pl_body_size(code_expr(prepare_nonallocating(ordinary, large...)))
    @test k([0.3], Vector{Float64}[], Vector{Float64}[]) == 0.0
    @test_throws DimensionMismatch k([0.3], rows, rows[1:2])

    # Exercise Base's recursive sum too. Its Reverse can allocate a tape
    # even for a preallocated view (Enzyme snag reverse-of-a-loo-d9773a80).
    long = ([-0.4], pl_rows([0, 2000, 1]), [[0.5, 0.25]])
    value, g = ad_value_and_gradient!(ad, zeros(1), long...)
    refvalue, refg = ad_value_and_gradient!(plain, zeros(1), long...)
    @test value ≈ refvalue
    @test g ≈ refg
    @test pl_bytes(k, long...) == 0

    # Each slot follows its own operand's type. A left fold would lose the
    # small terms between the two large ones.
    row = ones(Float32, 4097)
    row[1], row[end] = 1f8, -1f8
    mixed = (Float32[1], [row], [[0.5]])
    k = prepare_nonallocating(ordinary, mixed...)
    @test k(mixed...) === ordinary(mixed...) === abs2(sum(row) + 0.25)
    @test pl_bytes(k, mixed...) == 0

    # Another reader observes the original dense vector, never a descriptor.
    other = prepare_nonallocating(PL.lane_other_reader, [0.5], rows;
                                  have = (:u, :rows), want = :total)
    @test other([0.5], rows) == sum(r -> (sum(r) + first(r)) / 2, rows)
end

@testset "a cell's sum of a selection of a computed vector fills a kernel-owned prefix" begin
    ordinary = prepare(PL.lane_selection; have = (:q, :x, :indices), want = :total)
    small = pl_selection_data(8, [5, 0, 12, 1])
    k = prepare_nonallocating(ordinary, small...)
    # Selections longer than Base's pairwise block, and a slot that shrinks
    # back to a shorter prefix.
    long = pl_selection_data(64, [1500, 3, 2100])
    for args in (small, long, small)
        saved = deepcopy(args)
        @test k(args...) === ordinary(args...) === pl_selection(args...)
        @test pl_bytes(k, args...) == 0
        @test args == saved
    end
    many = pl_selection_data(64, [16 + mod1(i, 48) for i in 1:40])
    @test k(many...) === ordinary(many...)
    @test k(many...) ≈ pl_selection(many...)
    @test pl_bytes(k, many...) == 0
    q, x, _ = small
    @test k(q, Vector{Float64}[], Vector{Int}[]) === 0.0
    # Every position is checked before an entry is read, as Julia's indexing
    # checks it, and a later call is unaffected.
    for bad in ([[1, 9], Int[], [1], [2]], [[2], Int[], [0], [2]])
        @test_throws BoundsError ordinary(q, x, bad)
        @test_throws BoundsError k(q, x, bad)
    end
    @test k(small...) === pl_selection(small...)
    # Unit ranges select through the same checks.
    total = prepare(PL.lane_selection_total; have = (:q, :x, :indices), want = :total)
    ranges = [1:3, 4:8, 1:0, 2:2]
    by_range = prepare_nonallocating(total, q, x, ranges)
    @test by_range(q, x, ranges) === total(q, x, ranges) ===
        sum([sum((q .* r)[i]) for (r, i) in zip(x, ranges)])
    @test pl_bytes(by_range, q, x, ranges) == 0
    @test_throws BoundsError total(q, x, [1:3, 4:9, 1:0, 2:2])
    @test_throws BoundsError by_range(q, x, [1:3, 4:9, 1:0, 2:2])
    # The program is the same for every data size.
    structure = pl_body_size(code_expr(k))
    @test first(structure) > 0
    @test structure == pl_body_size(code_expr(prepare_nonallocating(ordinary, many...)))
end

@testset "strict reverse through a cell's sum of a selection" begin
    ordinary = prepare(PL.lane_selection; have = (:q, :x, :indices), want = :total)
    data = pl_selection_data(16, [5, 0, 24, 1, 16])
    k = prepare_nonallocating(ordinary, data...)
    ad = prepare_ad(k, PL_BACKEND, data...; active = :q, type_stability = :error,
                    type_stability_level = :all)
    plain = prepare_ad(ordinary, PL_BACKEND, data...; active = :q)
    g, refg = similar(first(data)), similar(first(data))
    other = (0.5 .* first(data), pl_selection_data(16, [3, 40, 0])[2:3]...)
    for args in (data, other, data)
        saved = deepcopy(args)
        value, _ = ad_value_and_gradient!(ad, g, args...)
        refvalue, _ = ad_value_and_gradient!(plain, refg, args...)
        primal = k(args...)
        @test primal === pl_selection(args...)
        # Enzyme can start the SIMD sum with one square where Base uses two.
        # For these selections the two groupings differ by at most one ulp.
        @test value isa typeof(primal)
        @test prevfloat(primal) <= value <= nextfloat(primal)
        @test refvalue ≈ value
        # Repeated positions accumulate; clamped entries contribute nothing.
        @test g ≈ refg
        @test g ≈ pl_selection_gradient(args...)
        @test pl_bytes(k, args...) == 0
        @test pl_ad_bytes(ad, g, args...) == 0 skip = !PL_ENZYME_REPAIRED
        @test args == saved
    end
end

@testset "gradients of a cell's sum with a call of the kernel in between" begin
    # The array that the cells share and its shadow serve rows that grow and shrink
    # from one gradient to the next.
    ordinary = prepare(PL.lane_selection; have = (:q, :x, :indices), want = :total)
    start = pl_selection_data(16, [3, 20, 5])
    k = prepare_nonallocating(ordinary, start...)
    ad = prepare_ad(k, PL_BACKEND, start...; active = :q)
    q = first(start)
    g = similar(q)
    for counts in ([3, 20, 5], [1, 2], [24, 0, 7], [40, 1], [2, 60, 2], [5])
        args = (q, pl_selection_data(16, counts)[2:3]...)
        between = (q, pl_selection_data(16, reverse(counts) .+ 9)[2:3]...)
        for _ in 1:2
            fill!(g, NaN)
            value, _ = ad_value_and_gradient!(ad, g, args...)
            @test value ≈ pl_selection(args...)
            @test g ≈ pl_selection_gradient(args...)
            @test k(between...) === pl_selection(between...)
        end
    end
end

@testset "a summed selection keeps the vector sum order" begin
    ordinary = prepare(PL.lane_selection_total; have = (:q, :x, :indices), want = :total)
    k = prepare_nonallocating(ordinary, [1.0, 2.0], [[1.0, 2.0]], [[2, 1]])
    # Magnitudes spread over many decades: summed in another order (a left
    # fold, or the lazy selection's own loop), the result differs.
    n = 4097
    row = [(-1)^j * 10.0^mod(7j, 29) * (1 + sin(j)) for j in 1:n]
    reference(q, x, I) = sum([sum((q .* r)[i]) for (r, i) in zip(x, I)])
    for I in ([collect(1:n)], [reverse(collect(1:n))], [[1, 2, 2, n], Int[]])
        x = fill(row, length(I))
        args = (ones(n), x, I)
        picked = row[first(I)]
        length(picked) > 1024 && @test foldl(+, picked) != sum(picked)
        @test k(args...) === ordinary(args...) === reference(args...)
        @test pl_bytes(k, args...) == 0
    end
end

@testset "a cell's sum takes the author's own method for a vector" begin
    # Rows and selections that grow, shrink and are empty.
    _, x, I = pl_selection_data(24, [20, 3, 0, 24])
    x = [r[1:n] for (r, n) in zip(x, (24, 5, 0, 12))]
    I = [mod1.(i, max(1, length(r)))[1:min(end, 7length(r))] for (i, r) in zip(I, x)]
    own(r, i, a) = (sum(PL.halved, r .- a), sum(PL.thirds, r .* a),
                    sum(PL.halved, r[i]), sum(PL.thirds, (r .- a)[i]))
    right = [own(r, i, 0.3) for (r, i) in zip(x, I)]
    @test right[1] == (1024.0, 2024.0, 1020.0, 2020.0) && right[3] == (1000.0, 2000.0, 1000.0, 2000.0)
    for k in (prepare(PL.lane_own_sums), prepare_nonallocating(PL.lane_own_sums, x, I, 0.3))
        @test k(x, I, 0.3) == right
        @test k(reverse(x), reverse(I), 0.3) == reverse(right)
        @test k(x, I, 0.3) == right
    end
    # Any other sum keeps the array that all cells share.
    kept(k) = count("_plate_vector_sum", string(code_expr(k)))
    @test kept(prepare_nonallocating(PL.lane_own_sums, x, I, 0.3)) == 0
    filled = filter(!isempty, x)
    k = prepare_nonallocating(PL.lane_mixed_sums, filled, 0.3)
    @test kept(k) == 3
    for (cell, r) in zip(k(filled, 0.3), filled)
        y = r .- 0.3
        @test cell[1] ≈ sum(y) && cell[2] ≈ sum(abs2, y) && cell[3] ≈ sum(Float32, y) && cell[3] isa Float32
        @test cell[4] === 1000.0 + length(r)
    end
    k = prepare_nonallocating(PL.lane_far_sums, filled, 0.3)
    @test kept(k) == 3
    for (cell, r) in zip(k(filled, 0.3), filled)
        y = r .- 0.3
        @test cell[1] ≈ sum(abs2, y) && cell[2] ≈ 2sum(y) && cell[3] ≈ 2sum(y)
        @test cell[4] === 3000.0 + length(r)
    end
end

@testset "sums of a computed vector, a row's selection and a matrix row" begin
    q, x, I = pl_selection_data(24, [20, 3, 0, 24])
    named = prepare_nonallocating(
        prepare(PL.lane_named_squares; have = (:q, :x), want = :total), q, x)
    @test named(q, x) === sum([sum(abs2, pl_calibrated(q, r)) for r in x])
    @test pl_bytes(named, q, x) == 0
    rows = prepare_nonallocating(
        prepare(PL.lane_row_selection; have = (:x, :indices), want = :total), x, I)
    @test rows(x, I) === sum([sum(abs2, r[i]) for (r, i) in zip(x, I)])
    @test pl_bytes(rows, x, I) == 0
    @test_throws BoundsError rows(x, [[25], Int[], Int[], Int[]])
    M = [sin(0.3i + 0.11j) for i in 1:5, j in 1:40]
    picked = [5, 1, 1, 3]
    matrix = prepare_nonallocating(
        prepare(PL.lane_matrix_rows; have = (:M, :rows), want = :total), M, picked)
    @test matrix(M, picked) === sum([sum(abs2, M[i, :]) for i in picked])
    @test pl_bytes(matrix, M, picked) == 0
    # A selection another call reads too keeps its copy, and the sum reads it.
    J = [[1, 2], [3], [4, 4], [5]]
    shared = prepare_nonallocating(
        prepare(PL.lane_selection_shared; have = (:q, :x, :indices), want = :total),
        q, x, J)
    @test shared(q, x, J) ===
        sum([sum(abs2, pl_calibrated(q, r)[i]) + maximum(pl_calibrated(q, r)[i])
             for (r, i) in zip(x, J)])
    keywords = prepare_nonallocating(
        prepare(PL.lane_selection_init; have = (:q, :x, :indices), want = :total), q, x, I)
    @test keywords(q, x, I) ===
        sum([sum(abs2, pl_calibrated(q, r)[i]; init = 0.0) for (r, i) in zip(x, I)])
end

# A plate may fill the rows it returned last, unless an operand holds one of them, at
# any depth.
const ScanStep = @NamedTuple{h::Float64, density::Float64}
@kernel scaled_records(mu::Vector{Float64}, x::Vector{Vector{Float64}},
                       steps::Vector{Vector{ScanStep}}) = begin
    rows = plate(mu, x, steps) do m, row, s
        m .+ row .* s[1].h
    end
    total = sum(plate(rows) do r
        sum(abs2, r)
    end)
end
@kernel shifted_records(mu::Vector{Float64}, held) = begin
    rows = plate(mu, held) do m, r
        m .+ r.row .* r.h
    end
end
row_bytes(k, args...) = (k(args...); k(args...); @allocated k(args...))
# Whether a plate of `k` checks its operands before it fills its rows.
checks_rows(k) = any(getfield(k, :caches)) do slot
    slot isa Ref && hasproperty(slot[], :spans) && slot[].spans !== nothing
end
@testset "returned rows and nested operands" begin
    mu, x = [0.5, -1.0, 2.0], [[0.1i * j for j in 1:4] for i in 1:3]
    steps = [[ScanStep((0.3i, 0.0)), ScanStep((9.0, 0.0))] for i in 1:3]
    expected = [m .+ row .* s[1].h for (m, row, s) in zip(mu, x, steps)]
    k = prepare_nonallocating(scaled_records, mu, x, steps; want = :rows, type_stability = :error)
    @test checks_rows(k)
    @test k(mu, x, steps) == expected
    @test row_bytes(k, mu, x, steps) == 0

    total = prepare_nonallocating(scaled_records, mu, x, steps; want = :total, type_stability = :error)
    @test total(mu, x, steps) ≈ sum(sum(abs2, r) for r in expected)
    ad = prepare_ad(total, AutoEnzyme(; mode = Enzyme.Reverse), mu, x, steps; active = :mu,
                    type_stability = :error)
    g = similar(mu)
    @test first(ad_value_and_gradient!(ad, g, mu, x, steps)) ≈ total(mu, x, steps)
    @test g ≈ [2sum(r) for r in expected]

    # The last result comes back inside an operand, in another cell's place: in the field
    # that the cells read, or two arrays deep in one that they do not.
    fresh(i) = [0.1i * j for j in 1:4]
    for hold in ((row, i) -> (; row, h = 0.5),
                 (row, i) -> (; row = fresh(i), h = 0.5, parts = [[9.0], row]))
        held = [hold(fresh(i), i) for i in 1:3]
        shifted(held) = [m .+ r.row .* r.h for (m, r) in zip(mu, held)]
        k = prepare_nonallocating(shifted_records, mu, held; want = :rows, type_stability = :error)
        @test checks_rows(k)
        rows = k(mu, held)
        @test rows == shifted(held) && k(mu, held) === rows
        again = [hold(rows[i], i) for i in (2, 3, 1)]
        kept = deepcopy(again)
        next = k(mu, again)
        @test next == shifted(kept) && again == kept
        @test !any(Base.mightalias(n, r) for n in next, r in rows)
    end
end
