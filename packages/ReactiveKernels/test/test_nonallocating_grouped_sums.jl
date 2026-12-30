module NonallocatingGroupedSumsTests
using ReactiveKernels, MutatingFunctions, Test
const RK = ReactiveKernels
const logsumexp = RK.LogExpFunctions.logsumexp

# Instrument the cell only in this test. The result remains opaque to Julia
# even when all the rows in a particular binding have the same type.
const visits = Any[]
@noinline function observe(x)
    push!(visits, x)
    Base.inferencebarrier(x)
end

@kernel selected(w, x, s) = begin
    q = plate(x, s, Ref(w)) do a, flag, z
        if flag
            observe(a)
        else
            observe(z[1])
        end
    end
    return sum(q)
end

@kernel nested(w, x, s) = begin
    result = plate(x, s, Ref(w)) do row, flags, weights
        q = plate(row, flags, Ref(weights)) do a, flag, z
            if flag
                observe(a)
            else
                observe(z[1])
            end
        end
        sum(q)
    end
    return result
end

prepare_sum(spec, data, args, reuse) = reuse ?
    prepare_nonallocating(spec, args...; bound = data) : prepare(spec; bound = data)

# Same first occurrences and counts, including the zero at row 3. Only
# order within the second half of Julia's pairwise reduction changes.
split_rows(tail) = Any[0xff, Int8(1), fill(Int8(0), 511)..., tail..., fill(Int8(0), 509)...]
const a = split_rows(Any[0xff, Int8(1), 0xff])
const b = split_rows(Any[0xff, 0xff, Int8(1)])
const cases = (Any[0xff, Int8(1), fill(Int8(0), 6)...],
               Any[true, Int8(127), fill(Int8(0), 6)...],
               Any[0x01, -2, fill(Int8(0), 6)...],
               Any[0x01, Int8(-2), fill(Int8(0), 6)...],
               repeat(Any[true, Int8(1), 0x01], 5), a[1:1024], a, b)

@testset "Grouped totals use Julia's sum of the original cell values" begin
    w = Float64[]  # the unselected arm would read past the end
    for reuse in (false, true)
        for x in cases
            s = trues(length(x))
            live = prepare_sum(selected, (;), (w, x, s), reuse)
            @test live(w, x, s) === sum(x)
            k = prepare_sum(selected, (; x, s), (w,), reuse)
            empty!(visits)
            @test k(w) === sum(x)
            @test length(visits) == 3
            @test all(i -> visits[i] === x[i], 1:3)
        end
        x = collect(cases)
        s = trues.(length.(x))
        for bound in (false, true)
            args = bound ? (w,) : (w, x, s)
            k = prepare_sum(nested, bound ? (; x, s) : (;), args, reuse)
            empty!(visits)
            result = k(args...)
            @test length(result) == length(x)
            @test all(i -> result[i] === sum(x[i]), eachindex(x))
            @test length(visits) == (bound ? 3 * length(x) : sum(length, x))
        end
        ragged = [Float64[], fill(1.0, 8)]
        k = prepare_sum(nested, (x = ragged, s = trues.(length.(ragged))), (w,), reuse)
        @test k(w) == sum.(ragged)
        @test_throws ArgumentError prepare_sum(selected, (x = Any[], s = Bool[]), (w,), reuse)(w)
    end
end

@testset "Shared code keeps each binding's row order" begin
    cache = PreparationCache()
    w = Float64[]
    bind(x) = prepare!(cache, selected; bound = (; x, s = trues(length(x))))
    u, v = bind(a), bind(b)
    for (first, second) in ((u, v), (prepare_nonallocating(u, w), prepare_nonallocating(v, w)))
        @test first.f === second.f
        @test first(w) === sum(a)
        @test second(w) === sum(b)
        @test first(w) === sum(a)
    end
end

@kernel gathered(w::Vector{Float64}, ids::Vector{Int}, x) = begin
    values = ReactiveKernels._readonly_gather(w, ids)
    q = plate(x, values) do a, z
        if z > 0
            observe(a)
        else
            error("bad row")
        end
    end
    return sum(q)
end

@kernel residual(w::Vector{Float64}, ids, x::Vector{Float64}) = begin
    values = ReactiveKernels._readonly_gather(w, ids)
    q = plate(x, values) do a, z
        -0.5 * (a - z)^2
    end
    return sum(q)
end

@kernel residual_view(w, ids, x::Vector{Float64}) = begin
    values = ReactiveKernels._readonly_gather(w, ids)
    q = plate(x, values) do a, z
        -0.5 * (a - z)^2
    end
    return sum(q)
end

@kernel offset(w, x, addend) = begin
    total = sum(getindex.(Ref(w), x)) + addend
    cells = plate(x, Ref(w)) do i, z
        z[i]
    end
    @recipe total = ReactiveKernels._grouped_sum(cells, addend)
    return total
end

@kernel mass(w::Float64, x::Vector{Float64}) = begin
    q = plate(x, w) do a, z
        cell::Float64 = a * z
        cell
    end
    return logsumexp(q)
end

@testset "Gather runs, optional offset and counted log mass" begin
    # Three runs of nine representatives. The gather's result port has no
    # declaration, but the dense parent and indices determine its elements.
    keys = repeat(Int32[1, 3, 4]; inner = 27)
    data = repeat(Float64.(1:9); inner = 3, outer = 3)
    weights = [1.0, 2.0, 3.0, 4.0]
    grouped = prepare(residual; bound = (x = data, ids = keys))
    @test !any(c -> c isa RK._CellRowOrder, grouped.constants)
    for k in (grouped, prepare_nonallocating(grouped, weights))
        @test k(weights) == -0.5 * sum(abs2, data .- weights[keys])
        @test occursin("run_partial", string(k.ast))
    end
    wview = view(weights, :)
    @test_throws MethodError grouped(wview)
    dynamic = prepare(residual_view; bound = (x = data, ids = keys))
    for k in (dynamic, prepare_nonallocating(dynamic, wview))
        @test k(wview) == grouped(weights)
        @test !occursin("run_partial", string(k.ast))
    end
    # The statistics cost model should see 27 representative cells.
    p = dynamic.plan
    known = Dict(RK.canon_id(p.graph, only(r.outputs).id) => r.op.value
                 for r in p.recipes if r.op isa RK._BoundConstant)
    plate = only(r for r in p.recipes if r.op isa RK._AuthoredPlateOp)
    @test RK._ls_plate_rows(p.graph, plate, known) == 27

    # Eight distinct rows at a single index would normally earn a run partial.
    x = repeat(Any[0xff, Int8(1), Int8(0), Int8(2), Int8(3), Int8(4), Int8(5), Int8(6)], 8)
    ids = ones(Int, length(x))
    for reuse in (false, true)
        k = prepare_sum(gathered, (; x, ids), ([1.0],), reuse)
        empty!(visits)
        @test k([1.0]) === sum(x)
        @test length(visits) == 8
        @test !any(r -> r.op === RK._readonly_gather_runs, k.plan.recipes)
        empty!(visits)
        @test_throws ErrorException k([-1.0])
        @test isempty(visits)
        rows = [1, 2, 3, 3, 3, 3, 3, 3]
        w = first(cases)[1:3]
        k = prepare_sum(offset, (x = rows, addend = 2), (w,), reuse)
        @test k(w) === sum(w[rows]) + 2
        @test any(r -> r.op === RK._plate_repeated_sum, k.plan.recipes)
        values = repeat([1.0, 2.0, 2.0], 200)
        k = prepare_sum(mass, (x = values,), (2.0,), reuse)
        @test k(2.0) ≈ logsumexp(2 .* values)
        @test any(r -> r.op === RK._plate_repeated_logsumexp, k.plan.recipes)
    end
end

# A method's inferred return type can change while the prepared kernel and
# the types of its arguments stay the same. Call it in both worlds.
entry(i, w) = Int8(i + w)
@kernel revised(w::Int, x::Vector{Int}) = begin
    q = plate(x, w) do i, z
        entry(i, z)
    end
    return sum(q)
end
const rows = [1, 2, 3, 3, 3, 3, 3, 3]
const cache = PreparationCache()
const held = prepare!(cache, revised; bound = (x = rows,))
const held_reuse = prepare_nonallocating(held, 0)
const before = (held(0), held_reuse(0))

entry(i, w) = i == 1 ? 0xff : Int8(i == 2 ? 1 : w)
@testset "A later method can change the cell types" begin
    @test before === (sum(rows), sum(rows))
    expected = sum(Any[entry(i, 0) for i in rows])
    rebound = prepare!(cache, revised; bound = (x = rows,))
    for k in (held, held_reuse, rebound, prepare_nonallocating(rebound, 0))
        @test k(0) === expected
    end
end

const calls = Ref(0)
@noinline function scale(a, w)
    calls[] += 1
    w * a + 0.5
end
@kernel floating(w, x) = begin
    q = plate(x, Ref(w)) do a, z
        scale(a, z[1])
    end
    return sum(q)
end

function check_float(k, w, expected)
    k(w)
    calls[] = 0
    @test k(w) === expected
    @test calls[] == 3
    @test (@allocated k(w)) == 0
end

@testset "Grouping preserves homogeneous cells and streams inferred values" begin
    for reuse in (false, true)
        for x in (fill(true, 8), fill(0xff, 8), fill(Int8(127), 8), fill(2.0, 8),
                  repeat([[1], [2], [3]], 8))
            w = Float64[]
            k = prepare_sum(selected, (; x, s = trues(length(x))), (w,), reuse)
            empty!(visits)
            value = k(w)
            @test typeof(value) === typeof(sum(x))
            @test value == sum(x)
            @test length(visits) == (eltype(x) <: Vector ? 3 : 1)
        end
        w = [3.0]
        x = repeat([1.0, 2.0, 3.0], 1000)
        k = prepare_sum(floating, (; x), (w,), reuse)
        check_float(k, w, sum(w[1] .* x .+ 0.5))
    end
end

end
