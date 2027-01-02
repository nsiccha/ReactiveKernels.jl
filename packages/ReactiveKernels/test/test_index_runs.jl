module IndexRunAcceptance
using ReactiveKernels, Enzyme, DifferentiationInterface, Test
include("type_stability_audit.jl")
include("prepared_structure.jl")
using .TypeStabilityAudit: findings, ad_call_findings
const RK=ReactiveKernels
@kernel subject(q::Vector{Float64},idx::Vector{Int},x::Vector{Float64})=begin
    gathered=ReactiveKernels._readonly_gather(q,idx)
    terms=plate(gathered,x) do a,z
        -0.5*(z-a)^2
    end
    total::Float64=sum(terms)
    return total
end
@kernel typed_keys(q::Vector{Float64}, idx, x::Vector{Float64}) = begin
    a = ReactiveKernels._readonly_gather(q, idx)
    cells = plate(a, x) do ai, xi
        -0.5 * (xi - ai)^2
    end
    total::Float64 = sum(cells)
    return total
end
@kernel multiple(q::Vector{Float64},idx::Vector{Int},other::Vector{Int},x::Vector{Float64})=begin
    a=ReactiveKernels._readonly_gather(q,idx)
    b=ReactiveKernels._readonly_gather(q,other)
    terms=plate(a,b,x) do left,right,z
        -0.5*(z-left-right)^2
    end
    total::Float64=sum(terms)
    return total
end
@kernel matrix_subject(q::Vector{Float64},idx::Vector{Int},x::Matrix{Float64})=begin
    gathered=ReactiveKernels._readonly_gather(q,idx)
    terms=plate(gathered,x) do a,z
        -0.5*(z-a)^2
    end
    total::Float64=sum(terms)
    return total
end
@kernel nonlinear_subject(q::Vector{Float64},idx::Vector{Int},x::Vector{Float64})=begin
    gathered=ReactiveKernels._readonly_gather(q,idx)
    terms=plate(gathered,x) do a,z
        sin(a)*z+exp(a)/(1+z*z)
    end
    total::Float64=sum(terms)
    return total
end
# Cells holding vectors: each run's partial total starts from its first cell.
@kernel vector_subject(q::Vector{Float64},idx::Vector{Int},x::Vector{Float64})=begin
    gathered=ReactiveKernels._readonly_gather(q,idx)
    terms=plate(gathered,x) do a,z
        [z-a,a*z]
    end
    total=sum(terms)
    value=total[1]-0.5*total[2]
    return value
end
function oracle(q,idx,x)
    value=0.;g=zero(q)
    for i in eachindex(idx)
        d=x[i]-q[idx[i]];value-=.5*d*d;g[idx[i]]+=d
    end
    value,g
end
function verify(k,q,ref)
    pristine=copy(q)
    @test k(q)≈ref[1] rtol=1e-12 atol=1e-12
    ad=prepare_ad(k,AutoEnzyme(;mode=Enzyme.Reverse),q;active=:q,native_forward_batch=false)
    @test ad.backend.mode isa Enzyme.ReverseMode
    g=zero(q);v,_=ad_value_and_gradient!(ad,g,q)
    @test v≈ref[1] rtol=1e-12 atol=1e-12
    @test g≈ref[2] rtol=1e-11 atol=1e-11
    @test q==pristine
end
@testset "bound integer keys and stable row order" begin
    q = [0.6, -0.2, 1.4, -0.1]
    cache = PreparationCache()
    sorted = repeat(Int32[1, 3, 4], inner = 8) # level 2 is empty
    shuffled = repeat(Int32[3, 4, 1], 8)
    for idx in (sorted, shuffled, fill(UInt8(2), 24), 1:4, Int16[])
        x = sin.(eachindex(idx))
        k = prepare!(cache, typed_keys; bound = (; idx, x))
        verify(k, q, oracle(q, idx, x))
        if idx === sorted
            @test isempty(RK._bound_row_groups((idx,)).order)
        elseif idx === shuffled
            # Rows are not moved to make runs: the same keys out of order
            # keep the flat loop over the authored rows.
            @test !isempty(RK._bound_row_groups((idx,)).order)
            @test !occursin("run_partial", string(k.ast))
        end
    end
    # Reuse the same key and data objects after changing their row order.
    # The old and new bindings each see the same complete observations.
    idx, x = copy(sorted), cos.(eachindex(sorted))
    perm = vec(permutedims(reshape(1:length(idx), 8, 3)))
    before = prepare!(cache, typed_keys; bound = (; idx, x))
    ref = oracle(q, idx, x)
    verify(before, q, ref)
    idx .= idx[perm]
    x .= x[perm]
    after = prepare!(cache, typed_keys; bound = (; idx, x))
    @test occursin("run_partial", string(before.ast))
    @test !occursin("run_partial", string(after.ast))
    verify(after, q, ref)
    # Weighted representatives share their gathered parameter's reverse
    # accumulation over consecutive equal keys, also when a key returns
    # later, and keep one read per representative where the keys interleave.
    returning = [(g, z + shift) for (g, shift) in ((Int32(1), 0), (Int32(3), 0),
                                                    (Int32(1), 9), (Int32(4), 0)) for z in 1:9]
    for (base, runs) in (([(g, z) for g in Int32[1, 3, 4] for z in 1:9], true),
                         (returning, true),
                         ([(g, z) for z in 1:9 for g in Int32[1, 3, 4]], false))
        rows = reduce(vcat, (fill(row, 2 + mod(i, 4)) for (i, row) in enumerate(base)))
        idx, x = first.(rows), Float64.(last.(rows))
        k = prepare!(cache, typed_keys; bound = (; idx, x))
        @test occursin("_multiplicity", string(k.ast))
        @test occursin("run_partial", string(k.ast)) == runs
        verify(k, q, oracle(q, idx, x))
    end
    # Keys that already have runs keep the authored rows until the rows
    # repeat twice on average: below that the runs alone are at least as fast.
    @test !RK._cell_weight_over_runs_pays(84, 48)
    @test RK._cell_weight_over_runs_pays(96, 48)
    distinct = [(g, z) for g in Int32[1, 3, 4] for z in 1:16]
    for (copies, weighted) in (((2, 2, 2, 1), false), ((2,), true))
        rows = reduce(vcat, (fill(row, copies[1 + mod(i - 1, length(copies))])
                             for (i, row) in enumerate(distinct)))
        idx, x = first.(rows), Float64.(last.(rows))
        k = prepare!(cache, typed_keys; bound = (; idx, x))
        @test occursin("_multiplicity", string(k.ast)) == weighted
        @test occursin("run_partial", string(k.ast))
        verify(k, q, oracle(q, idx, x))
    end

    invalid = repeat(Int32[1, 5], 10)
    k = prepare!(cache, typed_keys; bound = (idx = invalid, x = cos.(eachindex(invalid))))
    @test_throws BoundsError k(q) # original gather checks the parameter axis
    for idx in (-3:-1, fill(big(typemax(Int)) + 100, 12))
        x = cos.(eachindex(idx))
        k = prepare!(cache, typed_keys; bound = (; idx, x))
        @test_throws BoundsError k(q)
    end

    # Two gathers through different maps. Weighted representatives that are
    # consecutive in both keys share one run map, also when whole blocks of
    # rows repeat later (representatives are first occurrences). Interleaved
    # keys keep both reads per representative.
    crossed(idx, other, x) = begin
        d = x .- q[idx] .- q[other]
        g = zero(q)
        for i in eachindex(d)
            g[idx[i]] += d[i]
            g[other[i]] += d[i]
        end
        (-0.5 * sum(abs2, d), g)
    end
    base = [(i, o, Float64(z)) for i in 1:2 for o in 3:4 for z in 1:10]
    interleaved = [(i, o, Float64(z)) for z in 1:10 for i in 1:2 for o in 3:4]
    for (rows, runs) in ((repeat(base; inner = 3), 2), (repeat(base, 3), 2),
                         (repeat(interleaved; inner = 3), 0))
        idx, other, x = getindex.(rows, 1), getindex.(rows, 2), getindex.(rows, 3)
        k = prepare(multiple; bound = (; idx, other, x))
        @test occursin("_multiplicity", string(k.ast))
        gathers = [r for r in k.lowered_recipes if r isa RK.Recipe && r.op === RK._readonly_gather_runs]
        @test length(gathers) == runs
        runs == 2 && @test first(gathers).inputs[3] == last(gathers).inputs[3]
        verify(k, q, crossed(idx, other, x))
    end
    # Distinct rows keep the plate as authored, whatever their key order.
    idx = repeat([1, 2, 3, 2], 40)
    other = repeat([4, 2, 1, 3, 4], 32)
    x = cos.(eachindex(idx))
    k = prepare(multiple; bound = (; idx, other, x))
    @test !occursin("_multiplicity", string(k.ast))
    @test !occursin("run_partial", string(k.ast))
    verify(k, q, crossed(idx, other, x))

    # An integer used as data can be identity-sensitive. A gather through
    # the same integers depends only on their numerical coordinates.
    lanes_and_counts(values, indices = ()) = (g = RK._cell_groups(values, indices, ()); (g.lanes, g.counts))
    a, b = big(2), big(2)
    data = [a, b, a, b]
    @test lanes_and_counts((data,)) == ([1, 2], [2, 2])
    @test lanes_and_counts((), (data,)) == ([1], [4])
    mixed = Union{Int32,Int64}[Int32(1), Int64(1), Int32(1)]
    @test lanes_and_counts((mixed,)) == ([1, 2], [2, 1])

end
@testset "gather run setup at its scheduling boundaries" begin
    cache = PreparationCache()
    q = [0.6, -0.2, 1.4, -0.1]
    # A bound row column lets the plate score its actual gathers. A live row
    # column keeps authored order and only the contiguous metadata is usable.
    for bound_rows in (true, false), delta in (-1, 1)
        idx = repeat(collect(eachindex(q)); inner = 8)
        delta < 0 ? pop!(idx) : push!(idx, last(idx))
        x = sin.(eachindex(idx))
        bound = bound_rows ? (; idx, x) : (; idx)
        args = bound_rows ? (q,) : (q, x)
        k = prepare!(cache, subject; bound)
        @test occursin("run_partial", string(k.ast)) == (delta > 0)
        value, gradient = oracle(q, idx, x)
        @test k(args...) ≈ value
        ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...;
                        active = :q, native_forward_batch = false)
        g = zero(q)
        v, _ = ad_value_and_gradient!(ad, g, args...)
        @test v ≈ value
        @test g ≈ gradient
    end
end

@testset "index runs: binding, native semantics and Reverse" begin
    cache=PreparationCache();q=[.1,-.4,.3]
    # Few or many rows per key, unequal groups, and a key that reappears.
    shapes=(Int[],[1],repeat([1,2,3],inner=2),repeat([1,2,3],inner=7),
        repeat([1,2,3],inner=8),repeat([1,2,3],inner=16),
        [fill(2,16);1;3;fill(1,7)],
        [fill(2,17);fill(1,8);fill(3,9);fill(1,13)],repeat([3,1],inner=64))
    kernels=Any[];references=Any[];sources=Dict{Bool,Any}();asts=Dict{Bool,Expr}()
    for (idx,enabled) in zip(shapes,(false,false,false,false,true,true,false,true,true))
        x=[sin(i/3)/2 for i in eachindex(idx)]
        oldidx=copy(idx);oldx=copy(x)
        k=prepare!(cache,subject;bound=(;idx,x))
        push!(kernels,k);push!(references,oracle(q,idx,x))
        verify(k,q,last(references))
        changed=[-.8,.6,1.2]
        verify(k,changed,oracle(changed,idx,x))
        @test idx==oldidx && x==oldx
        if !haskey(sources,enabled)
            sources[enabled]=k.f
            asts[enabled]=k.ast
        else
            @test k.f===sources[enabled]
            @test k.ast==asts[enabled]
        end
        @test occursin("run_partial",string(k.ast))==enabled
        metas=[op.value for op in RK._kernel_ops(k) if op isa RK._BoundConstant && op.value isa RK._IndexRunData]
        @test length(metas)==1
        @test only(metas)[3]==length(idx)
        @test only(metas)[4]==enabled
        starts,stops=only(metas)[1:2]
        if enabled
            # Runs partition every observation exactly once, each with one
            # constant index, and boundaries separate different indices.
            @test reduce(vcat,(collect(a:b) for (a,b) in zip(starts,stops)))==collect(eachindex(idx))
            @test all(all(==(idx[a]),idx[a:b]) for (a,b) in zip(starts,stops))
            @test all(idx[stops[i]]!=idx[starts[i+1]] for i in 1:length(starts)-1)
        else
            @test isempty(starts) && isempty(stops)
        end
    end
    @test length(sources)==2
    @test sources[false]!==sources[true]
    # The active array length is a runtime property too. Distinct x per row:
    # identical rows would run once per distinct row instead (duplicate_cells.jl).
    q4=[q;0.7];idx4=fill(4,32);x4=[sin(i/3)/2 for i in 1:32]
    k4=prepare!(cache,subject;bound=(idx=idx4,x=x4))
    @test k4.f===sources[true]
    verify(k4,q4,oracle(q4,idx4,x4))
    # Earlier kernels retain their own constants after later rebindings.
    for (k,ref) in zip(kernels,references)
        @test k(q)≈ref[1] rtol=1e-12 atol=1e-12
    end
    @test occursin("run_partial",string(last(kernels).ast))
    @test RK._lower_index_runs_native(last(kernels).ast,RK._kernel_ops(last(kernels)))==last(kernels).ast
    @test isempty(findings(last(kernels),(typeof(q),)))
    audit_ad=prepare_ad(last(kernels),AutoEnzyme(;mode=Enzyme.Reverse),q;
        active=:q,native_forward_batch=false)
    @test isempty(ad_call_findings(audit_ad,q))
    idx=repeat([1,2],inner=32);x=fill(.25,length(idx))
    query=prepare(subject;bound=(;idx,x),want=(:gathered,:terms,:total))
    result=query(q)
    @test result[1] isa SubArray
    @test result[1]==q[idx]
    @test result[2]≈[-.5*(x[i]-q[idx[i]])^2 for i in eachindex(idx)]
    @test isempty([op for op in query.callables if op===RK._readonly_gather_runs])
    gather_query=prepare(subject;bound=(;idx,x),want=(:gathered,:total))
    gathered,total=gather_query(q)
    @test gathered isa SubArray
    @test parent(gathered)===q
    @test gathered==q[idx]
    @test total≈oracle(q,idx,x)[1]
    # A gather that binding can compute entirely has no residual gather to
    # optimize. Do not derive run metadata just to discard it in the prefix.
    bound_cache=PreparationCache()
    bound_gather=prepare!(bound_cache,subject;bound=(;q,idx))
    @test bound_gather(x)≈oracle(q,idx,x)[1]
    @test all(r->r.op!==RK._index_run_metadata && r.op!==RK._readonly_gather_runs,
        only(values(bound_cache.bound)).plan.recipes)
    # Distinct index maps vary inside runs: only the selected map is hoisted.
    other=repeat([3,1],length(idx)÷2)
    k=prepare(multiple;bound=(;idx,other,x))
    ref=0.;g=zero(q)
    for i in eachindex(idx)
        d=x[i]-q[idx[i]]-q[other[i]];ref-=.5*d*d
        g[idx[i]]+=d;g[other[i]]+=d
    end
    verify(k,q,(ref,g))
    # Original invalid-index behavior is retained (todo0arze4h).
    invalid=prepare(subject;bound=(idx=fill(4,32),x=fill(.25,32)))
    @test_throws BoundsError invalid(q)
end

@testset "index runs: retained loops across fresh data sizes" begin
    # No cached template can conceal data-dependent body replication here:
    # prepare afresh as both the number of runs and observations per run grow.
    shapes = []
    for (nruns,runlength) in ((1,8),(3,16),(9,64))
        idx=repeat(mod1.(1:nruns,3),inner=runlength)
        x=sin.(eachindex(idx))./2
        k=prepare(subject;bound=(;idx,x))
        @test occursin("run_partial",string(k.ast))
        # The grouped path iterates over runs and over observations in each run.
        shape = prepared_structure(k.ast)
        @test shape.depth >= 2
        push!(shapes, shape)
        verify(k,[.1,-.4,.3],oracle([.1,-.4,.3],idx,x))
    end
    @test all(==(first(shapes)), shapes)
end

@testset "index runs: multidimensional plate keeps its flat fallback" begin
    idx=repeat([3,1,2],inner=8)
    x=reshape(sin.(1:3length(idx)),length(idx),3)
    k=prepare(matrix_subject;bound=(;idx,x))
    for q in ([.1,-.4,.3],[-.8,.6,1.2])
        refs=[oracle(q,idx,x[:,j]) for j in axes(x,2)]
        verify(k,q,(sum(first,refs),sum(last,refs)))
    end
    @test RK._lower_index_runs_native(k.ast,RK._kernel_ops(k))==k.ast
end

@testset "index runs: cells that hold vectors" begin
    # snag summing-a-plate-eba2648d: a run's partial total was seeded with
    # `zero(total)`, which the first-cell placeholder of array cells lacks.
    for idx in (repeat([2,1,3],inner=8),[fill(1,11);fill(3,19)])
        x=sin.(eachindex(idx))./2
        k=prepare(vector_subject;bound=(;idx,x))
        @test occursin("run_partial",string(k.ast))
        for q in ([.1,-.4,.3],[-.8,.6,1.2])
            value=0.;g=zero(q)
            for i in eachindex(idx)
                a=q[idx[i]];z=x[i]
                value+=(z-a)-0.5*a*z
                g[idx[i]]+=-1-0.5*z
            end
            verify(k,q,(value,g))
        end
    end
end

@testset "index runs: nonlinear cells reuse the same transformation" begin
    for idx in (repeat([2,1,3,1],inner=8),[fill(1,11);fill(3,19)])
        x=cos.(eachindex(idx))
        k=prepare(nonlinear_subject;bound=(;idx,x))
        @test occursin("run_partial",string(k.ast))
        for q in ([.1,-.4,.3],[-.8,.6,1.2])
            value=0.;g=zero(q)
            for i in eachindex(idx)
                a=q[idx[i]];z=x[i]
                value+=sin(a)*z+exp(a)/(1+z*z)
                g[idx[i]]+=cos(a)*z+exp(a)/(1+z*z)
            end
            verify(k,q,(value,g))
        end
    end
end
end
