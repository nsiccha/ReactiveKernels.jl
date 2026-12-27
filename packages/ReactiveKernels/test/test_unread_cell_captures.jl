module UnreadCellCaptureTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# The body is already planned when a cell/partition query sees it. Its unused
# shared formal must not keep the entire producer of b in that query.
@kernel captured(x::AbstractVector{Float64}, y::AbstractVector{Float64},
                 lanes::Vector{Int}, key::Vector{Int}) = begin
    a = exp.(x)
    b = log.(y)
    cells = plate(lanes, Ref(a), Ref(b)) do i, A, B
        A[i]^2
    end
end

@kernel zipped(x::Vector{Float64}, unused::Vector{Float64}) = begin
    cells = plate(x, unused) do xi, ui
        xi^2
    end
end

astsize(x::Expr) = 1 + sum(astsize,x.args;init=0)
astsize(x) = 0

pair(i, x) = [i * x[1], i + x[2]]
combine(a, b) = a .* b
shifted(c) = (a, b) -> a .+ b .+ c

function row_query(call, bindings, bound)
    body = :(rows(x::Vector{Float64}, ids, p, c, other) = begin
        items = plate(ids) do i
            pair(i, x)
        end
        weights = plate(p, c) do j, k
            $call
        end
        return weights
    end)
    spec = kernel_from_expr(body; mod = @__MODULE__, bindings)
    cell = plate_cell(spec, :weights; index = :row, locality = :error)
    prepare(cell; have = (:x, :row, keys(bound)...), want = :weights_cell, bound)
end

@testset "a bound helper consumes just the selected producer row" begin
    x, seed = [2.0, 5.0], [1.5, -2.0]
    call = :(combine(items[j], other[k]))
    costs = map((32, 512)) do n
        bound = (; ids = 1:n, p = collect(n:-1:1), c = ones(Int, n), other = [[2.0, 3.0]])
        q = row_query(call, (; combine), bound)
        entry = only(e for e in partition_locality(q) if e.value === :items)
        @test (entry.status, entry.reason) == (:rows, :row_form)
        pb = prepare_ad_pullback(q, AutoEnzyme(; mode = Enzyme.Reverse), seed, x, 2; active = :x)
        for row in (2, n)
            j = bound.p[row]
            @test q(x, row) == combine(pair(j, x), only(bound.other))
            @test ad_pullback(pb, seed, x, row) == seed .* [2j, 3]
        end
        (astsize(code_expr(q)), @allocated(q(x, 2)), @allocated(ad_pullback(pb, seed, x, 2)))
    end
    @test first(costs) == last(costs)

    bound = (; ids = 1:3, p = [3, 0], c = [1, 1], other = [[2.0, 3.0]])
    # A closure shadows the module function of the same name.
    q = row_query(call, (; combine = shifted(0.5)), bound)
    @test only(e.status for e in partition_locality(q) if e.value === :items) === :rows
    @test q(x, 1) == pair(3, x) .+ only(bound.other) .+ 0.5
    @test_throws BoundsError q(x, 2)

    guarded = row_query(:(combine(x[1] > 0 ? items[j] : x, other[k])), (; combine), bound)
    @test guarded(-x, 2) == combine(-x, only(bound.other))
    @test_throws BoundsError guarded(x, 2)

    whole = row_query(:(combine(items, items[j])), (; combine = (a, b) -> sum(a) + b), bound)
    @test only(e.status for e in partition_locality(whole) if e.value === :items) === :shared
    @test whole(x, 1) == sum(i -> pair(i, x), bound.ids) + pair(3, x)
end

@testset "strict locality sees the producer behind a bound helper" begin
    function terms(source)
        body = :(groups(x::Vector{Float64}, rows, key) = begin
            z::Vector{Float64} = $source
            values = plate(rows) do j
                adjust(z[j])
            end
            return values
        end)
        kernel_from_expr(body; mod = @__MODULE__, bindings = (; adjust = abs2))
    end
    bound = (; rows = [3, 1, 3], key = [1, 2, 1])
    have = (:x, :rows, :key, :i)
    part = plate_partition(terms(:(2 .* x)), :values; by = :key, index = :i, locality = :error)
    q = prepare(part; have, want = :partition_total, bound)
    x = [1.0, 2.0, 3.0]
    @test q(x, 1) == 2abs2(2x[3])
    @test partition_footprint(q, x, 1).x == [3]
    # A cumulative sum needs a prefix, so the same indexed demand must be
    # reported if it would otherwise silently compute the entire vector.
    cell = plate_cell(terms(:(cumsum(x))), :values; index = :i, locality = :error)
    @test_throws PartitionLocalityError prepare(cell; have, want = :values_cell, bound)
end

@testset "already-built cells discard unread shared captures" begin
    sizes = Int[]
    for n in (3,300)
        x = sin.(1:n) ./ 10
        y = fill(-1.0,n) # log would fail if the unused producer ran.
        data = (;lanes=[n,1,1],key=[1,2,2])
        saved = deepcopy(data)
        for partition in (false,true)
            spec = partition ? plate_partition(captured,:cells;by=:key,index=:i) :
                plate_cell(captured,:cells;index=:i)
            want = partition ? :partition_total : :cells_cell
            for bound in (NamedTuple(),data)
                k = prepare(spec;have=(:x,:y,:lanes,:key,:i),want,bound)
                args(i) = isempty(bound) ? (x,y,values(data)...,i) : (x,y,i)
                for i in (1,2)
                    rows = partition ? data.lanes[findall(==(i),data.key)] : [data.lanes[i]]
                    @test k(args(i)...) ≈ sum(exp.(2 .* x[rows]))
                    fp = partition_footprint(k,args(i)...)
                    @test fp.x == sort(unique(rows))
                    @test isempty(fp.y)
                end
                isempty(bound) && continue
                ad = prepare_ad(k,AutoEnzyme(;mode=Enzyme.Reverse),x,y,1;active=:x)
                value,gradient = ad_value_and_gradient(ad,x,y,1)
                expected = zeros(n); expected[n] = 2exp(2x[n])
                @test value ≈ exp(2x[n])
                @test gradient ≈ expected
                inactive = prepare_ad(k,AutoEnzyme(;mode=Enzyme.Reverse),x,y,1;active=:y)
                @test all(iszero,last(ad_value_and_gradient(inactive,x,y,1)))
                partition && push!(sizes,astsize(code_expr(k)))
            end
        end
        @test data == saved
    end
    @test sizes[1] == sizes[2]
end

@testset "explicitly requested captures and batched domains remain live" begin
    data = (;lanes=[1,3],key=[1,2])
    q = prepare(plate_cell(captured,:cells;index=:i);
        have=(:x,:y,:lanes,:key,:i),want=(:cells_cell,:b),bound=data)
    x=[0.1,0.2,0.3]; y=[1.0,2.0,3.0]
    cell,b = q(x,y,1)
    @test cell ≈ exp(2x[1])
    @test b == log.(y)
    fp = partition_footprint(q,x,y,1).y
    @test fp === :whole || fp == [1,2,3]
    @test_throws DomainError q(x,-y,1)
    whole = prepare(zipped)
    @test whole([2.0],zeros(3)) == fill(4.0,3)
    @test isempty(whole([2.0],Float64[]))
    @test_throws DimensionMismatch whole([1.0,2.0],zeros(3))
end
end
