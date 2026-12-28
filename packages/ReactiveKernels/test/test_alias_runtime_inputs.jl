using Test, ReactiveKernels
using MutatingFunctions     # for `prepare_nonallocating`

@testset "requested runtime aliases retain their arguments" begin
    g = Graph()
    raw = value!(g, :raw, Float64)
    left = value!(g, :left, Float64)
    right = value!(g, :right, Float64)
    scale = value!(g, :scale, Float64)
    total = value!(g, :total, Float64)
    add!(g; inputs=(raw,), outputs=(left,), op=sin, cse_key=:same_sin)
    add!(g; inputs=(raw,), outputs=(right,), op=sin, cse_key=:same_sin)
    add!(g; inputs=(left,right,scale), outputs=(total,), op=(a,b,s)->s*(a+2b))
    have = (left,right,scale)
    p = plan(g; have, want=(total,))
    @test Tuple(v.name for v in inputs(p)) == (:left,:right,:scale)
    k = prepare(p)
    @test k(2.0,2.0,3.0) == 18.0
    @test_throws ArgumentError k(2.0,5.0,3.0)
    @test_throws ArgumentError k(2.0,2,3.0)
    @test_throws ArgumentError k(0.0,-0.0,3.0)
    @test isnan(k(NaN,NaN,3.0))
    # The same graph value cannot hold two different supplied values. This
    # constraint belongs to the join, including a cut that returns an input.
    direct = prepare(g; have, want=(left,right))
    @test direct(2.0,2.0,3.0) == (2.0,2.0)
    @test_throws ArgumentError direct(2.0,5.0,3.0)
    unused = prepare(g; have, want=(scale,))
    @test unused(2.0,2.0,3.0) == 3.0
    @test_throws ArgumentError unused(2.0,5.0,3.0)
    replanned = prepare(plan(p.graph; have=p.have, want=(scale,)))
    @test replanned(2.0,2.0,3.0) == 3.0
    @test_throws ArgumentError replanned(2.0,5.0,3.0)
    unused_plan = plan(g; have, want=(scale,))
    @test prepare(unused_plan; bound=(left=>2.0,right=>2.0))(3.0) == 3.0
    @test_throws ArgumentError prepare(unused_plan; bound=(left=>2.0,right=>5.0))
    data_cache = ReactiveKernels._DataValues(g)
    data_cache.supplied[ReactiveKernels.canon_id(g,left.id)] = 2.0
    @test_throws ArgumentError ReactiveKernels.partial_evaluation(p, (left,right),
        (2.0,5.0); _data_cache=data_cache)
    for bound in ((left=>2.0,), (right=>2.0,))
        residual = prepare(g; have, want=(total,), bound)
        @test length(inputs(residual)) == 2
        @test residual(2.0,3.0) == 18.0
        @test_throws ArgumentError residual(5.0,3.0)
        @test prepare(p; bound)(2.0,3.0) == 18.0
    end
    cache = PreparationCache()
    for x in (2.0,4.0)
        @test prepare!(cache,g; have, want=(total,), bound=(left=>x,))(x,3.0) == 9x
        @test prepare!(cache,g; have, want=(total,), bound=(right=>x,))(x,3.0) == 9x
        @test prepare!(cache,g; have, want=(total,), bound=(left=>x,right=>x))(3.0) == 9x
    end
    @test_throws ArgumentError prepare!(cache,g; have, want=(total,),
        bound=(left=>2.0,right=>5.0))
    @test Tuple(v.name for v in inputs(prepare!(cache,g; have=(right,left,scale),
        want=(total,)))) == (:right,:left,:scale)
    for reuse in (false,true), scheduled in (false,true)
        options = scheduled ? (; schedule=NativeScheduling(workers=1,chunk_size=2)) : (;)
        batch = vectorize(k; batched=:scale,reuse,options...)
        @test Tuple(v.name for v in inputs(batch)) == (:left,:right,:scale)
        @test batch(2.0,2.0,[3.0,4.0]) == [18.0,24.0]
        @test_throws ArgumentError batch(2.0,5.0,[3.0,4.0])
        lanes = vectorize(k; batched=(:left,:right),reuse,options...)
        @test lanes([2.0,3.0],[2.0,3.0],4.0) == [24.0,36.0]
        @test_throws ArgumentError lanes([2.0,3.0],[2.0,5.0],4.0)
    end
    # Preparing this boundary never mutates the shared source graph.
    @test ReactiveKernels.canon_id(g,left.id) == ReactiveKernels.canon_id(g,right.id)
    @test prepare(g; have=(raw,scale),want=(total,))(0.3,2.0) ≈ 6sin(0.3)
end

alias_input_length(x, n) = length(x) == n ? nothing : throw(DimensionMismatch("alias input length"))
@testset "alias slots preserve the selected input checks" begin
    g = Graph()
    raw = value!(g,:raw,Vector{Float64})
    left = value!(g,:left,Vector{Float64})
    right = value!(g,:right,Vector{Float64})
    n = value!(g,:n,Int)
    total = value!(g,:total,Float64)
    add!(g; inputs=(raw,),outputs=(left,),op=copy,cse_key=:copy)
    add!(g; inputs=(raw,),outputs=(right,),op=copy,cse_key=:copy)
    add!(g; inputs=(left,right),outputs=(total,),op=(a,b)->sum(a)+sum(b))
    push!(g.checks, ReactiveKernels.InputCheck(left.id,alias_input_length,(left,n)))
    k = prepare(g;have=(left,right,n),want=(total,))
    @test k([1.0,2.0],[1.0,2.0],2) == 6.0
    @test_throws DimensionMismatch k([1.0],[1.0],2)
    @test_throws ArgumentError k([1.0,2.0],[1.0,3.0],2)
    @test k(Float64[],Float64[],0) == 0.0
end

@testset "array aliases are checked without modifying caller storage" begin
    g = Graph()
    raw = value!(g,:raw,Vector{Float64})
    left = value!(g,:left,Vector{Float64})
    right = value!(g,:right,Vector{Float64})
    total = value!(g,:total,Float64)
    add!(g; inputs=(raw,),outputs=(left,),op=copy,cse_key=:same_copy)
    add!(g; inputs=(raw,),outputs=(right,),op=copy,cse_key=:same_copy)
    add!(g; inputs=(left,right),outputs=(total,),op=(a,b)->sum(a)+2sum(b))
    k = prepare(g;have=(left,right),want=(total,))
    for n in (0,1,7,31)
        a = Float64.(1:n)
        b = copy(a)
        @test k(a,b) == 3sum(a)
        @test k(a,a) == 3sum(a)
        @test a == b == Float64.(1:n)
        @test_throws ArgumentError k(a,[b;1.0])
        reusable = prepare_nonallocating(k,a,b)
        @test reusable(a,b) == 3sum(a)
        @test_throws ArgumentError reusable(a,[b;1.0])
        @test a == b == Float64.(1:n)
    end
end

@kernel runtime_alias_ragged(raw::Vector{Vector{Float64}}) = begin
    left = copy(raw)
    right = left
    total = sum(sum, left;init=0.0) + 2sum(sum, right;init=0.0)
    return total
end

@testset "ragged runtime alias values" begin
    k = prepare(runtime_alias_ragged;have=(:left,:right),want=:total)
    for x in (Vector{Float64}[], [Float64[]], [Float64[],[1.0,2.0],[3.0]])
        saved = deepcopy(x)
        @test k(x,deepcopy(x)) == 3sum(sum,x;init=0.0)
        @test_throws ArgumentError k(x,[deepcopy(x);[[1.0]]])
        @test x == saved
    end
end
