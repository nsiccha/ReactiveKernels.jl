using ReactiveKernels, LinearAlgebra, Test

module PlateBroadcastParityKernels
using ReactiveKernels

# A safe offset-axis fixture: unlike a bounds-check annotation, this explicit
# guard cannot be elided by a caller's @inbounds during a mistaken tile copy.
struct ShiftedVector{T} <: AbstractVector{T}
    data::Vector{T}
    start::Int
end
Base.size(v::ShiftedVector) = size(v.data)
Base.axes(v::ShiftedVector) = (v.start == 1 ? Base.OneTo(length(v.data)) :
                             v.start:(v.start + length(v.data) - 1),)
Base.IndexStyle(::Type{<:ShiftedVector}) = IndexLinear()
function Base.getindex(v::ShiftedVector, i::Int)
    i in axes(v, 1) || throw(BoundsError(v, i))
    v.data[i - v.start + 1]
end
Base.similar(v::ShiftedVector, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)

@kernel varying_plus(W::Matrix{Float64}, x::Vector{Vector{Float64}},
                     d::Vector{Vector{Float64}}) = begin
    out = plate(x, d) do v, z
        p = W * v
        q = p + z
        sum(q)
    end
    return out
end

@kernel varying_minus(W::Matrix{Float64}, x::Vector{Vector{Float64}},
                      d::Vector{Vector{Float64}}) = begin
    out = plate(x, d) do v, z
        p = W * v
        q = p - z
        sum(q)
    end
    return out
end

@kernel varying_dotted_plus(W::Matrix{Float64}, x::Vector{Vector{Float64}},
                            d::Vector{Vector{Float64}}) = begin
    out = plate(x, d) do v, z
        p = W * v
        q = p .+ z
        sum(q)
    end
    return out
end

@kernel varying_dotted_minus(W::Matrix{Float64}, x::Vector{Vector{Float64}},
                             d::Vector{Vector{Float64}}) = begin
    out = plate(x, d) do v, z
        p = W * v
        q = p .- z
        sum(q)
    end
    return out
end

@kernel shared_plus(W::Matrix{Float64}, x::Vector{Vector{Float64}}, u::Vector{Float64}) = begin
    out = plate(x) do v
        p = W * v
        q = p + u
        sum(q)
    end
    return out
end

@kernel shared_minus(W::Matrix{Float64}, x::Vector{Vector{Float64}}, u::Vector{Float64}) = begin
    out = plate(x) do v
        p = W * v
        q = p - u
        sum(q)
    end
    return out
end

@kernel shared_left_minus(W::Matrix{Float64}, x::Vector{Vector{Float64}}, u::Vector{Float64}) = begin
    out = plate(x) do v
        p = W * v
        q = u - p
        sum(q)
    end
    return out
end

@kernel shared_dotted_plus(W::Matrix{Float64}, x::Vector{Vector{Float64}}, u::Vector{Float64}) = begin
    out = plate(x) do v
        p = W * v
        q = p .+ u
        sum(q)
    end
    return out
end

@kernel shared_dotted_left_minus(W::Matrix{Float64}, x::Vector{Vector{Float64}}, u::Vector{Float64}) = begin
    out = plate(x) do v
        p = W * v
        q = u .- p
        sum(q)
    end
    return out
end

@kernel guarded(W::Matrix{Float64}, x::Vector{Vector{Float64}},
                u::Vector{Float64}, active::Vector{Bool}) = begin
    out = plate(x, active) do v, selected
        p = W * v
        selected ? sum(p + u) : 0.0
    end
    return out
end

@kernel shifted_plus(W::Matrix{Float64}, x::Vector{Vector{Float64}},
                     d::Vector{ShiftedVector{Float64}}) = begin
    out = plate(x, d) do v, z
        p = W * v
        q = p + z
        sum(q)
    end
    return out
end

# A lazy branch whose arm calls a kernel holding a plate that batches: the arm
# becomes a branch region (`_branch_regions`), lowered from its own plan.
@kernel summed_plus(W::Matrix{Float64}, x::Vector{Vector{Float64}},
                    d::Vector{Vector{Float64}}) = begin
    out = plate(x, d) do v, z
        p = W * v
        q = p + z
        sum(q)
    end
    return sum(out)
end

@kernel branched_plus(W::Matrix{Float64}, x::Vector{Vector{Float64}},
                      d::Vector{Vector{Float64}}, k::Int) = begin
    total = k > 0 ? summed_plus(W, x, d) : 0.0
    return total
end

end

const PBP = PlateBroadcastParityKernels
_pbp_cells(n) = [[0.1i, -0.2, 0.05i] for i in 1:n]
_pbp_offsets(n, width) = [[0.25j - 0.1i for j in 1:width] for i in 1:n]
_pbp_nodes(ex::Expr) = 1 + sum(_pbp_nodes, ex.args; init = 0)
_pbp_nodes(ex) = 1

function _pbp_prepared(spec, args)
    k = prepare(spec; exemplars = args)
    baseline = withenv("RK_BATCHED_PLATES" => "0") do
        prepare(spec; exemplars = args)
    end
    @test ReactiveKernels._runs_batched_plates(k)
    @test !ReactiveKernels._runs_batched_plates(baseline)
    # A preparation selecting the non-allocating program decides before
    # lowering whether a plate may batch (`_may_batch_plates`): it sees the
    # batched form the lowering plans, and none with the cell loop.
    may() = ReactiveKernels._may_batch_plates(
        ReactiveKernels._lowering_plan(ReactiveKernels.plan(spec)), map(typeof, args))
    @test may()
    @test !withenv(may, "RK_BATCHED_PLATES" => "0")
    k, baseline
end

# The ordinary vector + and - methods require equal axes. A tile represents
# each cell's vector as a row, so only its row axis may broadcast. These
# refusal checks enforce Julia's operation, not an RK-specific restriction.
@testset "plate broadcast parity" begin
@testset "tile arithmetic retains undotted vector shape requirements" begin
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    Wcopy = copy(W)
    for (spec, op) in ((PBP.varying_plus, +), (PBP.varying_minus, -))
        args = (W, _pbp_cells(20), _pbp_offsets(20, 2))
        k, baseline = _pbp_prepared(spec, args)
        for n in (0, 3, 16, 17, 256, 257)
            x, d = _pbp_cells(n), _pbp_offsets(n, 2)
            xcopy, dcopy = deepcopy(x), deepcopy(d)
            expected = [sum(op(W * v, z)) for (v, z) in zip(x, d)]
            @test k(W, x, d) ≈ expected
            @test k(W, x, d) ≈ baseline(W, x, d)
            @test x == xcopy
            @test d == dcopy
            if n > 0
                for width in (0, 1, 3)
                    mismatch = _pbp_offsets(n, width)
                    @test_throws DimensionMismatch [sum(op(W * v, z)) for (v, z) in zip(x, mismatch)]
                    @test_throws DimensionMismatch baseline(W, x, mismatch)
                    @test_throws DimensionMismatch k(W, x, mismatch)
                end
            end
        end
        # Both the number of cells and each cell's vector width remain runtime
        # values. Reusing the same prepared kernel permits another matching width.
        W3 = [W; 0.2 0.5 -0.1]
        x3, d3 = _pbp_cells(20), _pbp_offsets(20, 3)
        @test k(W3, x3, d3) ≈ [sum(op(W3 * v, z)) for (v, z) in zip(x3, d3)]
        # A ragged argument uses the retained cell loop, with the same failure.
        ragged = _pbp_offsets(20, 2)
        ragged[end] = [1.0]
        @test_throws DimensionMismatch k(W, _pbp_cells(20), ragged)
        @test_throws DimensionMismatch baseline(W, _pbp_cells(20), ragged)
        # Preparation with a larger data extent does not replicate emitted work.
        larger = prepare(spec; exemplars = (W3, _pbp_cells(257), _pbp_offsets(257, 3)))
        @test _pbp_nodes(code_expr(k)) == _pbp_nodes(code_expr(larger))
    end
    @test W == Wcopy
end

@testset "a shared vector has the same undotted contract on either side" begin
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    for (spec, op) in ((PBP.shared_plus, (p, u) -> p + u),
                       (PBP.shared_minus, (p, u) -> p - u),
                       (PBP.shared_left_minus, (p, u) -> u - p))
        k, baseline = _pbp_prepared(spec, (W, _pbp_cells(20), [0.25, -0.5]))
        for n in (0, 3, 20, 257)
            x, u = _pbp_cells(n), [0.25, -0.5]
            @test k(W, x, u) ≈ [sum(op(W * v, u)) for v in x]
            @test k(W, x, u) ≈ baseline(W, x, u)
            for bad in (Float64[], [0.25], [0.25, -0.5, 1.0])
                if n == 0
                    # No cell evaluates the otherwise-invalid addition.
                    @test isempty(k(W, x, bad))
                    @test isempty(baseline(W, x, bad))
                else
                    @test_throws DimensionMismatch baseline(W, x, bad)
                    @test_throws DimensionMismatch k(W, x, bad)
                end
            end
        end
    end
end

@testset "dotted tile arithmetic still broadcasts a singleton cell vector" begin
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    for (spec, op) in ((PBP.varying_dotted_plus, (p, d) -> p .+ d),
                       (PBP.varying_dotted_minus, (p, d) -> p .- d))
        k, baseline = _pbp_prepared(spec, (W, _pbp_cells(20), _pbp_offsets(20, 1)))
        for n in (0, 3, 20, 257), width in (1, 2)
            x, d = _pbp_cells(n), _pbp_offsets(n, width)
            @test k(W, x, d) ≈ [sum(op(W * v, z)) for (v, z) in zip(x, d)]
            @test k(W, x, d) ≈ baseline(W, x, d)
        end
    end
    for (spec, op) in ((PBP.shared_dotted_plus, (p, u) -> p .+ u),
                       (PBP.shared_dotted_left_minus, (p, u) -> u .- p))
        k, baseline = _pbp_prepared(spec, (W, _pbp_cells(20), [0.25]))
        for n in (0, 3, 20, 257)
            x, u = _pbp_cells(n), [0.25]
            @test k(W, x, u) ≈ [sum(op(W * v, u)) for v in x]
            @test k(W, x, u) ≈ baseline(W, x, u)
        end
    end
end

@testset "bound operands and inactive cell branches keep Julia's failures lazy" begin
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    x = _pbp_cells(20)
    for u in ([0.25, -0.5], [0.25])
        k = prepare(PBP.shared_plus; bound = (; W, u), exemplars = (x,))
        @test ReactiveKernels._runs_batched_plates(k)
        @test isempty(k(Vector{Float64}[]))
        if length(u) == size(W, 1)
            @test k(x) ≈ [sum(W * v + u) for v in x]
        else
            @test_throws DimensionMismatch k(x)
        end
    end
    u, active = [0.25], fill(false, 20)
    k = prepare(PBP.guarded; exemplars = (W, x, u, active))
    @test k(W, x, u, active) == zeros(20)
    active[end] = true
    @test_throws DimensionMismatch k(W, x, u, active)
end

@testset "a cell with offset axes keeps ordinary Julia indexing" begin
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    x = _pbp_cells(20)
    d = [PBP.ShiftedVector([0.25, -0.5], 1) for _ in x]
    k, baseline = _pbp_prepared(PBP.shifted_plus, (W, x, d))
    @test k(W, x, d) ≈ [sum(W * v + z) for (v, z) in zip(x, d)]
    shifted = [PBP.ShiftedVector(z.data, 0) for z in d]
    @test_throws DimensionMismatch [sum(W * v + z) for (v, z) in zip(x, shifted)]
    @test_throws DimensionMismatch baseline(W, x, shifted)
    @test_throws DimensionMismatch k(W, x, shifted)
end

# A branch region's arms are lowered with exemplar types of their own, so the
# pre-pass cannot plan their plates' batched forms from the enclosing plan; it
# leaves the decision to the lowering, and a selecting preparation keeps the
# ordinary program wherever an arm runs its plate as matrix products.
@testset "a lazy branch's arm may batch its plate: the pre-pass leaves it to the lowering" begin
    W = [0.3 -0.2 0.5; 0.1 0.4 -0.3]
    x, d = _pbp_cells(20), _pbp_offsets(20, 2)
    args = (W, x, d, 1)
    k = prepare(PBP.branched_plus; exemplars = args)
    @test ReactiveKernels._runs_batched_plates(k)
    lowered = ReactiveKernels._branch_regions(
        ReactiveKernels._lowering_plan(ReactiveKernels.plan(PBP.branched_plus)))
    @test any(r -> r.op isa ReactiveKernels._BranchRegion, lowered.recipes)
    @test ReactiveKernels._may_batch_plates(lowered, map(typeof, args))
    selected = prepare(ReactiveKernels.plan(PBP.branched_plus); exemplars = args,
        _nonallocating = ReactiveKernels._NonallocatingSelection(Returns(true)))
    @test selected isa ReactiveKernels.PreparedKernel
    @test ReactiveKernels._runs_batched_plates(selected)
    @test selected(args...) ≈ sum(sum(W * v + z) for (v, z) in zip(x, d))
    @test selected(W, x, d, 0) == 0.0
end

end # plate broadcast parity
