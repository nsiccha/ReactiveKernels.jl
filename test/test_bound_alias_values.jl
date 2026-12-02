using Test, ReactiveKernels

@testset "equivalent bound values share their canonical port" begin
    g = Graph()
    raw = value!(g, :raw, Vector{Float64})
    left = value!(g, :left, Vector{Float64})
    right = value!(g, :right, Vector{Float64})
    scale = value!(g, :scale, Float64)
    total = value!(g, :total, Float64)
    add!(g; inputs = (raw,), outputs = (left,), op = copy, cse_key = :copied)
    add!(g; inputs = (raw,), outputs = (right,), op = copy, cse_key = :copied)
    add!(g; inputs = (left, right, scale), outputs = (total,),
        op = (a, b, s) -> s * (sum(a) + sum(b)))
    p = plan(g; have = (left, right, scale), want = (total,))
    @test ReactiveKernels.canon_id(g, left.id) == ReactiveKernels.canon_id(g, right.id)
    for data in (Float64[], [0.2, 0.7], collect(1.0:41.0))
        other = copy(data)
        saved = copy(data)
        bound = (left => data, right => other)
        k = prepare(g; have = (left, right, scale), want = (total,), bound)
        @test k(3.0) ≈ 6 * sum(data)
        @test prepare(p; bound)(3.0) ≈ k(3.0)
        @test prepare(partial_evaluation(p, (left, right), (data, other)))(3.0) ≈ k(3.0)
        @test data == saved && other == saved
    end

    # A cached preparation must still check each later binding. One graph
    # value cannot hold two different supplied values at the same time.
    @test_throws ArgumentError prepare(g; have = (left, right, scale), want = (total,),
        bound = (left => [1.0], right => [2.0]))
    @test_throws ArgumentError partial_evaluation(p, (left, right), ([1.0], [2.0]))
    @test prepare(g; have = (left, right, scale), want = (total,),
        bound = (left => [4.0], right => [4.0]))(3.0) == 24.0
end

@testset "bound aliases retain types and distinct values remain distinct" begin
    g = Graph()
    raw = value!(g, :raw, Any)
    left = value!(g, :left, Any)
    right = value!(g, :right, Any)
    other = value!(g, :other, Any)
    add!(g; inputs = (raw,), outputs = (left,), op = identity, cse_key = :shared)
    add!(g; inputs = (raw,), outputs = (right,), op = identity, cse_key = :shared)
    p = plan(g; have = (left, right, other), want = (left, right, other))
    k = prepare(p; bound = (left => NaN, right => NaN, other => 3.0))
    @test isequal(k(), (NaN, NaN, 3.0))
    # Equal numbers with different types can dispatch differently; they
    # cannot both supply the same canonical value.
    @test_throws ArgumentError prepare(p; bound = (left => 1, right => 1.0))
    @test_throws ArgumentError prepare(p; bound = (left => 0.0, right => -0.0))
end
