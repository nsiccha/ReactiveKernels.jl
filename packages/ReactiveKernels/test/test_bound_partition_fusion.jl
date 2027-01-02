using ReactiveKernels
using DifferentiationInterface
using Enzyme
using MutatingFunctions
using Test

module BoundPartitionFusion
using ReactiveKernels

@kernel chain(x::Vector{Float64}, y::Vector{Bool}, q::Vector{Float64}) = begin
    location = plate(x, Ref(q)) do xi, qq
        xi + qq[1]
    end
    pointwise = plate(location, y) do li, yi
        cell::Float64 = yi ? li * li : -li
        cell
    end
    total::Float64 = sum(pointwise)
end
end

@testset "bound branch preserves producer fusion and native reverse" begin
    RK = ReactiveKernels
    C = BoundPartitionFusion
    q = [0.3]
    y = Bool[true, false, true, false, true, false, true]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    reference(x) = sum(yi ? (xi + q[1])^2 : -(xi + q[1])
                       for (xi, yi) in zip(length(x) == 1 ? fill(only(x), length(y)) : x, y))
    gradient(x) = [sum(yi ? 2 * (xi + q[1]) : -1.0
                       for (xi, yi) in zip(length(x) == 1 ? fill(only(x), length(y)) : x, y))]

    for x in ([0.1, -0.4, 0.7, 0.2, -0.6, 0.9, 0.3], [0.25])
        before = copy(x)
        bound = prepare(C.chain; bound = (; y))
        # The producer has no separate array recipe: only the two selected
        # branch arms remain. This is true for a singleton broadcast as well.
        @test count(r -> r.op isa RK._AuthoredPlateOp, bound.plan.recipes) == 2
        @test bound(x, q) ≈ reference(x)
        ad = prepare_ad(bound, backend, x, q; active = :x)
        g = similar(x)
        value, _ = ad_value_and_gradient!(ad, g, x, q)
        @test value ≈ reference(x)
        if length(x) == 1
            @test g ≈ gradient(x)
        else
            @test g ≈ [yi ? 2 * (xi + q[1]) : -1.0 for (xi, yi) in zip(x, y)]
        end
        @test x == before
    end

    x = [0.1, -0.4, 0.7, 0.2, -0.6, 0.9, 0.3]
    exposed = prepare(C.chain; want = (:total, :location), bound = (; y))
    @test first(exposed(x, q)) ≈ reference(x)
    @test last(exposed(x, q)) ≈ x .+ q[1]
    @test count(r -> r.op isa RK._AuthoredPlateOp, exposed.plan.recipes) == 3

    all_true = prepare(C.chain; bound = (; y = fill(true, length(y))))
    @test count(r -> r.op isa RK._AuthoredPlateOp, all_true.plan.recipes) == 1
    @test all_true(x, q) ≈ sum((x .+ q[1]) .^ 2)
    mixed = prepare(C.chain; bound = (; y))
    @test_throws DimensionMismatch mixed([0.1, 0.2], q)
    # With `branch_arms = :all` the arm no lane takes is a plate over no lanes,
    # and the program is the mixed binding's (RK 0.1.119).
    every = prepare(C.chain; bound = (; y = fill(true, length(y))), branch_arms = :all)
    @test count(r -> r.op isa RK._AuthoredPlateOp, every.plan.recipes) == 2
    @test every(x, q) ≈ sum((x .+ q[1]) .^ 2)
    @test typeof(every) == typeof(prepare(C.chain; bound = (; y), branch_arms = :all))

    cache = PreparationCache()
    first_mask = prepare!(cache, C.chain; bound = (; y))
    entry = only(values(cache.bound))
    fused = only(values(entry.fused))
    second_y = reverse(y)
    second_mask = prepare!(cache, C.chain; bound = (; y = second_y))
    @test only(values(entry.fused)) === fused
    @test count(r -> r.op isa RK._AuthoredPlateOp, fused) == 1
    @test first_mask(x, q) ≈ reference(x)
    @test second_mask(x, q) ≈ sum(yi ? (xi + q[1])^2 : -(xi + q[1])
                                  for (xi, yi) in zip(x, second_y))
end

module BoundAxisFusion
using ReactiveKernels

# `x` has no declared type, so only its bound value shows that `location` is a
# vector and not one number.
@kernel counts(slope::Float64, x, y::Vector{Int}) = begin
    location = plate(slope, x) do b, xi
        b * xi
    end
    pointwise = plate(y, location) do yi, l
        cell::Float64 = yi == 0 ? -exp(l) : yi * l - exp(l)
        cell
    end
    total::Float64 = sum(pointwise)
end

# `x` reaches the plates through a step that runs at every call, so the plates'
# own inputs do not show whether it is a vector or one number.
@kernel moved_counts(slope::Float64, x, y::Vector{Int}) = begin
    moved = slope .* x
    location = plate(moved) do m
        2.0 * m
    end
    pointwise = plate(y, location) do yi, l
        yi * l
    end
    total::Float64 = sum(pointwise)
end
end

@testset "a location over an untyped bound column is read in place by the split law" begin
    RK = ReactiveKernels
    K = BoundAxisFusion.counts
    b, x, y = 0.7, [0.5, 0.25, -0.5, 1.0, 0.0], [0, 2, 0, 1, 3]
    reference(b, x, y) = sum(yi * b * xi - exp(b * xi) for (xi, yi) in zip(x, y))
    plates(k) = count(r -> r.op isa RK._AuthoredPlateOp, k.plan.recipes)
    cache = PreparationCache()
    # One plate per arm, and none that stores the location. The second binding
    # of the cache has the types of the first; the third has others.
    for (k, x, y) in ((prepare(K; bound = (; x, y)), x, y),
                      (prepare!(cache, K; bound = (; x, y)), x, y),
                      (prepare!(cache, K; bound = (; x = 2 .* x, y = [1, 0, 0, 4, 0])), 2 .* x, [1, 0, 0, 4, 0]),
                      (prepare!(cache, K; bound = (; x = [1, 0, 2, -1, 3], y)), [1, 0, 2, -1, 3], y))
        @test plates(k) == 2
        @test k(b) ≈ reference(b, x, y)
    end
    # One number is no axis: every row reads the same location.
    one = prepare!(cache, K; bound = (; x = 0.5, y))
    @test one(b) ≈ reference(b, fill(0.5, 5), y)
end

@testset "a merged program is kept per type of the bound values" begin
    K = BoundAxisFusion.moved_counts
    b, y = 0.7, [0, 2, 0, 1, 3]
    cache = PreparationCache()
    for x in ([0.5, 0.25, -0.5, 1.0, 0.0], 0.5)
        @test prepare!(cache, K; bound = (; x, y))(b) ≈ sum(y .* (2.0 .* (b .* x)))
    end
    @test length(only(values(cache.bound)).fused) == 2
end

module BranchOutsidePlates
using ReactiveKernels

@kernel scored(q::Vector{Float64}, w::Vector{Float64}) = begin
    scale::Float64 = q[1]
    prior::Float64 = scale < 0 ? -Inf : log(2.0) - 2.0 * scale
    rows::Float64 = sum(plate(q, w) do a, b
        a * b
    end)
    total::Float64 = prior + rows
end
end

@testset "a gradient call holds no graph of a branch's arms" begin
    RK = ReactiveKernels
    function holds_graph(x, seen = Base.IdSet{Any}())
        x isa Union{RK.Graph,RK.KernelSpec} && return true
        (isbits(x) || x isa Union{Type,Module,Symbol,String,Method} || x in seen) && return false
        ismutable(x) && push!(seen, x)
        x isa Array && return !isbitstype(eltype(x)) &&
            any(i -> isassigned(x, i) && holds_graph(x[i], seen), eachindex(x))
        any(i -> isdefined(x, i) && holds_graph(getfield(x, i), seen), 1:nfields(x))
    end
    K = BranchOutsidePlates.scored
    q, w = [0.4, 0.3, -0.2], [1.0, 2.0, 0.5]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for (k, args) in ((prepare_nonallocating(K, q, w), (q, w)),
                      (prepare_nonallocating(K, q; bound = (; w)), (q,)))
        # The kernel keeps the graphs for lowering; the call does without them.
        @test holds_graph(k.callables)
        @test !holds_graph(RK._ad_kernel_call(k, args, Val(1)))
        @test holds_graph(k.callables)
        ad = prepare_ad(k, backend, args...; active = :q)
        value, slopes = ad_value_and_gradient(ad, args...)
        @test value ≈ log(2.0) - 2.0 * q[1] + sum(q .* w)
        @test slopes ≈ w .- [2.0, 0.0, 0.0]
        @test first(ad_value_and_gradient(ad, [-0.1, 0.3, -0.2], args[2:end]...)) == -Inf
    end
end
