# What a compiled reactive state shares with its caller and with other states. Included
# by `test_stateful.jl` with `prepare_reactive`, and by `test_reactive_nonallocating.jl`
# with `prepare_reactive_nonallocating`, whose slots are filled again in place.
using LinearAlgebra: Diagonal
function test_reactive_ownership(make)
    head(v) = view(v, 1:2)
    chain = Graph()
    x, a, b, top = value!(chain, :x, Vector{Float64}), value!(chain, :a, Vector{Float64}),
        value!(chain, :b, Vector{Float64}), value!(chain, :top, AbstractVector{Float64})
    total = value!(chain, :total, Float64)
    add!(chain, x => a, copy)
    add!(chain, a => b, reverse)
    add!(chain, a => top, head)
    add!(chain, b => total, sum)
    program = make(chain; have = (x,), want = (b, top, total))

    @testset "a frozen array stays the caller's" begin
        state, mine = program([1.0, 2.0, 3.0]), [10.0, 20.0, 30.0]
        freeze!(state, a, mine)
        @test get!(state, b) == [30.0, 20.0, 10.0]
        unfreeze!(state, a)
        @test get!(state, b) == [3.0, 2.0, 1.0] && mine == [10.0, 20.0, 30.0]
        seeded = program([1.0, 2.0, 3.0]; frozen = Dict(a.id => mine))
        @test get!(seeded, b) == [30.0, 20.0, 10.0]
        unfreeze!(seeded, a)
        @test get!(seeded, b) == [3.0, 2.0, 1.0] && mine == [10.0, 20.0, 30.0]
        ReactiveKernels.assign!(state, statevalue(state, a), mine)
        @test get!(state, b) == [30.0, 20.0, 10.0]
        set!(state, x, [4.0, 5.0, 6.0])
        @test get!(state, b) == [6.0, 5.0, 4.0] && mine == [10.0, 20.0, 30.0]
    end
    @testset "a frozen view keeps its values" begin
        state = program([1.0, 2.0, 3.0])
        freeze!(state, top)
        set!(state, x, [7.0, 8.0, 9.0])
        @test get!(state, total) == 24.0 && get!(state, top) == [1.0, 2.0]
        unfreeze!(state, top)
        @test get!(state, top) == [7.0, 8.0]
    end
    @testset "a checkpoint keeps its values" begin
        state = program([1.0, 2.0, 3.0])
        saved = checkpoint(state, (b,))
        replay = program([0.0, 0.0, 0.0]; frozen = saved)
        set!(state, x, [7.0, 8.0, 9.0])
        @test get!(state, b) == [9.0, 8.0, 7.0]
        @test only(values(saved)) == [3.0, 2.0, 1.0] == get!(replay, b)
        @test get!(replay, total) == 6.0
    end
    @testset "copyto! leaves the caller's array alone" begin
        mine, theirs = [1.0, 2.0, 3.0], [7.0, 8.0, 9.0]
        destination, source = program(mine), program(theirs)
        get!(source, total)
        copyto!(destination, source)
        @test get!(destination, x) == [7.0, 8.0, 9.0] && get!(destination, total) == 24.0
        mutate!(v -> v .= 0.0, destination, x)
        @test get!(destination, b) == zeros(3)
        @test mine == [1.0, 2.0, 3.0] && theirs == [7.0, 8.0, 9.0] && get!(source, b) == [9.0, 8.0, 7.0]
        # The arrays that the first copy made are filled again.
        copyto!(destination, source)
        kept = get!(destination, x)
        again(destination, source) = @allocated copyto!(destination, source)
        again(destination, source)
        @test again(destination, source) == 0
        @test get!(destination, x) === kept && kept == [7.0, 8.0, 9.0]
        @test copyto!(source, source) === source && get!(source, b) == [9.0, 8.0, 7.0]
    end
    @testset "copyto! of a value that is its input's array" begin
        g = Graph()
        x, flat, total = value!(g, :x, Vector{Float64}), value!(g, :flat, Vector{Float64}), value!(g, :total, Float64)
        add!(g, x => flat, vec)
        add!(g, flat => total, sum)
        program = make(g; have = (x,), want = (total,))
        for start in (program, _ -> copy(program([1.0, 2.0, 3.0])))
            destination, source = start([1.0, 2.0, 3.0]), program([7.0, 8.0, 9.0])
            get!(destination, total)
            freeze!(source, flat, [10.0, 20.0, 30.0])
            copyto!(destination, source)
            @test get!(destination, x) == [7.0, 8.0, 9.0] && get!(destination, flat) == [10.0, 20.0, 30.0]
        end
    end
    @testset "a copy shares no array: $(T)" for (T, initial, value, change!) in (
            (Vector{Float64}, () -> [1.0, 2.0], sum, v -> v[1] = 100.0),
            (Vector{Vector{Float64}}, () -> [[1.0, 2.0], [3.0]], v -> sum(sum, v), v -> v[1][1] = 100.0),
            (@NamedTuple{loc::Vector{Float64}}, () -> (; loc = [1.0, 2.0]), r -> sum(r.loc), r -> r.loc[1] = 100.0),
            (Tuple{Vector{Float64},Int}, () -> ([1.0, 2.0], 3), t -> sum(t[1]), t -> t[1][1] = 100.0),
            (Diagonal{Float64,Vector{Float64}}, () -> Diagonal([1.0, 2.0]), sum, D -> D.diag[1] = 100.0),
            (Dict{Symbol,Vector{Float64}}, () -> Dict(:loc => [1.0, 2.0]), d -> sum(d[:loc]), d -> d[:loc][1] = 100.0))
        g = Graph()
        s, t = value!(g, :s, T), value!(g, :t, Float64)
        add!(g, s => t, value)
        program = make(g; have = (s,), want = (t,))
        original = program(initial())
        before = get!(original, t)
        for twin in (copy(original), copyto!(program(initial()), original))
            mutate!(change!, twin, s)
            @test get!(twin, t) != before
            @test value(get!(original, s)) == before == get!(original, t)
        end
    end
end
