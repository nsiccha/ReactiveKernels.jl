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

@testset "Grouped cells of unknown type run once per distinct row" begin
    w = Float64[]  # the unselected arm would read past the end
    x = repeat([1.0, 2.0, 4.0], 8)
    for reuse in (false, true)
        k = prepare_sum(selected, (; x, s = trues(length(x))), (w,), reuse)
        empty!(visits)
        @test k(w) === sum(x)
        @test visits == [1.0, 2.0, 4.0]
        ragged = [Float64[], fill(1.0, 8), x]
        k = prepare_sum(nested, (x = ragged, s = trues.(length.(ragged))), (w,), reuse)
        empty!(visits)
        @test k(w) == sum.(ragged)
        @test length(visits) == 4
        @test_throws ArgumentError prepare_sum(selected, (x = Any[], s = Bool[]), (w,), reuse)(w)
    end
end

# The array's declared type holds for the grouped cells too.
@kernel declared(cut::Float64, x::Vector{Float64}) = begin
    q::Vector{Float64} = plate(x) do a
        a > cut ? 2 : 1
    end
    return sum(q)
end

@testset "A declared array type converts the grouped cells" begin
    x = repeat([1.0, 2.0]; inner = 3)
    for reuse in (false, true)
        @test prepare_sum(declared, (; x), (1.5,), reuse)(1.5) === 9.0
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

@kernel mass(w::Float64, x::Vector{Float64}) = begin
    q = plate(x, w) do a, z
        cell::Float64 = a * z
        cell
    end
    return logsumexp(q)
end

@testset "Gather runs and counted log mass" begin
    # Three runs of nine representatives. The gather's result port has no
    # declaration, but the dense parent and indices determine its elements.
    keys = repeat(Int32[1, 3, 4]; inner = 27)
    data = repeat(Float64.(1:9); inner = 3, outer = 3)
    weights = [1.0, 2.0, 3.0, 4.0]
    grouped = prepare(residual; bound = (x = data, ids = keys))
    for k in (grouped, prepare_nonallocating(grouped, weights))
        @test k(weights) == -0.5 * sum(abs2, data .- weights[keys])
        @test occursin("run_partial", string(k.ast))
    end
    wview = view(weights, :)
    @test_throws MethodError grouped(wview)
    dynamic = prepare(residual_view; bound = (x = data, ids = keys))
    for k in (dynamic, prepare_nonallocating(dynamic, wview))
        @test k(wview) == grouped(weights)
    end
    # The statistics cost model should see 27 representative cells.
    p = dynamic.plan
    known = Dict(RK.canon_id(p.graph, only(r.outputs).id) => r.op.value
                 for r in p.recipes if r.op isa RK._BoundConstant)
    plate = only(r for r in p.recipes if r.op isa RK._AuthoredPlateOp)
    @test RK._ls_plate_rows(p.graph, plate, known) == 27

    # Eight distinct rows at a single index.
    x = repeat(1.0:8.0, 8)
    ids = ones(Int, length(x))
    for reuse in (false, true)
        k = prepare_sum(gathered, (; x, ids), ([1.0],), reuse)
        empty!(visits)
        @test k([1.0]) === sum(x)
        @test length(visits) == 8
        empty!(visits)
        @test_throws ErrorException k([-1.0])
        @test isempty(visits)
        values = repeat([1.0, 2.0, 2.0], 200)
        k = prepare_sum(mass, (x = values,), (2.0,), reuse)
        @test k(2.0) ≈ logsumexp(2 .* values)
        @test any(r -> r.op === RK._plate_repeated_logsumexp, k.plan.recipes)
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
    @test k(w) ≈ expected
    @test calls[] == 3
    @test (@allocated k(w)) == 0
end

@testset "Grouping keeps the sum of each cell type and streams inferred values" begin
    for reuse in (false, true)
        for x in (fill(true, 8), fill(0xff, 8), fill(Int8(127), 8), fill(2.0, 8),
                  repeat([[1], [2], [3]], 8), Any[0x01, -2, fill(Int8(0), 6)...])
            w = Float64[]
            k = prepare_sum(selected, (; x, s = trues(length(x))), (w,), reuse)
            empty!(visits)
            value = k(w)
            @test value == sum(x)
            # An `Int` counts the rows, where Julia's sum of `UInt8` is a `UInt`.
            eltype(x) === UInt8 || @test typeof(value) === typeof(sum(x))
            @test length(visits) == length(unique(x))
        end
        w = [3.0]
        x = repeat([1.0, 2.0, 3.0], 1000)
        k = prepare_sum(floating, (; x), (w,), reuse)
        check_float(k, w, sum(w[1] .* x .+ 0.5))
    end
end

end
