# What a compiled reactive state shares with its caller and with other states. Included
# by `test_stateful.jl` with `prepare_reactive`, and by `test_reactive_nonallocating.jl`
# with `prepare_reactive_nonallocating`, whose slots are filled again in place.
using LinearAlgebra: Diagonal
# An array type without a way to write an entry.
struct NeverWritten <: AbstractVector{Float64}
    entries::Vector{Float64}
end
Base.size(v::NeverWritten) = size(v.entries)
Base.getindex(v::NeverWritten, i::Int) = v.entries[i]
# A model: a program with its data.
struct ProgramWithData{K,D}
    program::K
    data::D
end
struct HoldsArray
    entries::Vector{Float64}
end
@kernel doubled_number(q::Float64) = begin twice = 2q end
# Nodes that can hold themselves, directly or in what they hold.
struct NodeWithChildren
    children::Vector{NodeWithChildren}
    entries::Vector{Float64}
end
struct NodeWithAnything
    around::Vector{Any}
    entries::Vector{Float64}
end
scaled_by(q) = y -> q .* y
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
    @testset "a view of the state itself can be frozen" begin
        state = program([1.0, 2.0, 3.0])
        freeze!(state, top, view(get!(state, x), 1:2))
        mutate!(v -> v .= 0, state, x)
        @test get!(state, top) == [1.0, 2.0] && get!(state, total) == 0.0
    end
    @testset "a tuple of views of one array is copied whole" begin
        g, V = Graph(), typeof(view([0.0], 1:1))
        whole, first_one, parts = value!(g, :whole, Vector{Float64}), value!(g, :first_one, Int), value!(g, :parts, Tuple{V,V})
        add!(g, (whole, first_one) => parts, (v, k) -> (view(v, 1:2), view(v, k:k+1)))
        state = make(g; have = (whole, first_one), want = (parts,))([1.0, 2.0, 3.0, 4.0], 2)
        get!(state, parts)
        other = copy(state)
        set!(state, first_one, 3)
        get!(state, parts)
        copyto!(other, state)
        @test get!(other, parts) == ([1.0, 2.0], [3.0, 4.0])
    end
    @testset "a tuple takes the arrays of another in the other order" begin
        g = Graph()
        pair, result = value!(g, :pair, Tuple{Vector{Float64},Vector{Float64}}), value!(g, :result, Float64)
        add!(g, pair => result, p -> p[1][1] + 10 * p[2][1])
        state = make(g; have = (pair,), want = (result,))(([1.0], [2.0]))
        other = copy(state)
        set!(state, pair, reverse(get!(other, pair)))
        copyto!(other, state)
        @test get!(other, pair) == ([2.0], [1.0]) && get!(other, result) == 12.0
    end
    @testset "copyto! reads no array that it has filled" begin
        local x, program
        g = Graph()
        x, y, result = value!(g, :x, Vector{Float64}), value!(g, :y, Vector{Float64}), value!(g, :result, Float64)
        add!(g, (x, y) => result, (x, y) -> x[1] + 10 * y[1])
        program = make(g; have = (x, y), want = (result,))
        state = program([1.0], [2.0])
        other = copy(state)
        set!(state, x, get!(other, y))
        set!(state, y, get!(other, x))
        copyto!(other, state)
        for s in (state, other)
            @test get!(s, x) == [2.0] && get!(s, y) == [1.0] && get!(s, result) == 12.0
        end
        # `state` has an array of `other`, which has one of its own after the copy.
        state = program([1.0], [2.0])
        other = copy(state)
        set!(state, x, get!(other, x))
        copyto!(other, state)
        copyto!(other, program([5.0], [6.0]))
        @test get!(state, x) == [1.0] && get!(state, result) == 21.0 && get!(other, result) == 65.0
        # An array in a list.
        g = Graph()
        pair, result = value!(g, :pair, Tuple{Vector{Float64},Vector{Vector{Float64}}}), value!(g, :result, Float64)
        add!(g, pair => result, p -> p[1][1] + 10 * p[2][1][1])
        state = make(g; have = (pair,), want = (result,))(([1.0], [[2.0]]))
        other = copy(state)
        set!(state, pair, ([3.0], [get!(other, pair)[1]]))
        copyto!(other, state)
        @test get!(other, pair) == ([3.0], [[1.0]]) && get!(other, result) == 13.0
    end
    @testset "a program with its data is shared, as on its own" begin
        g, model = Graph(), ProgramWithData(prepare(doubled_number), [1.0, 2.0])
        held, result = value!(g, :held, typeof(model)), value!(g, :result, Float64)
        add!(g, held => result, m -> sum(m.data))
        state = make(g; have = (held,), want = (result,))(model)
        get!(state, result)
        other = copy(state)
        copyto!(other, state)
        @test get!(other, held) === model && get!(other, result) == 3.0
        @test only(values(checkpoint(state, (result,)))) == 3.0
    end
    @testset "what is computed from a frozen view follows it" begin
        g = Graph()
        input, twin, start, second, result = value!(g, :input, Vector{Float64}), value!(g, :twin, Vector{Float64}),
            value!(g, :start, AbstractVector{Float64}), value!(g, :second, AbstractVector{Float64}), value!(g, :result, Float64)
        add!(g, input => twin, copy)
        add!(g, twin => start, head)
        add!(g, start => second, v -> view(v, 2:2))
        add!(g, second => result, sum)
        state = make(g; have = (input,), want = (twin, start, second, result))([1.0, 2.0, 3.0])
        @test get!(state, second) == [2.0]
        freeze!(state, start)
        set!(state, input, [7.0, 8.0, 9.0])
        @test get!(state, twin) == [7.0, 8.0, 9.0]
        @test get!(state, start) == [1.0, 2.0] && get!(state, second) == [2.0] && get!(state, result) == 2.0
    end
    @testset "a frozen part of a container keeps its values: $(T), $(part)" for (T, initial, part, change!) in (
            (Vector{Vector{Float64}}, () -> [[1.0, 2.0], [3.0]], first, r -> r[1][1] = 100.0),
            (Vector{Vector{Float64}}, () -> [[1.0, 2.0], [3.0]], r -> r[1:2], r -> r[1][1] = 100.0),
            (Vector{Vector{Float64}}, () -> [[1.0, 2.0], [3.0]], r -> (; one = r[1], two = 2.0), r -> r[1][1] = 100.0),
            (Dict{Symbol,Vector{Float64}}, () -> Dict(:loc => [1.0, 2.0]), d -> d[:loc], d -> d[:loc][1] = 100.0),
            (Dict{Symbol,Vector{Float64}}, () -> Dict(:loc => [1.0, 2.0]), d -> [d[:loc]], d -> d[:loc][1] = 100.0),
            (Base.RefValue{Vector{Float64}}, () -> Ref([1.0, 2.0]), r -> r[], r -> r[][1] = 100.0),
            (Base.RefValue{Vector{Float64}}, () -> Ref([1.0, 2.0]), r -> (r[],), r -> r[][1] = 100.0),
            # Empty at first: from Julia 1.11 on, it takes new memory when it grows.
            (Dict{Symbol,Float64}, () -> Dict{Symbol,Float64}(), d -> (; table = d), d -> d[:loc] = 100.0),
            (Set{Int}, () -> Set{Int}(), s -> (; table = s), s -> push!(s, 100)),
            (Vector{Float64}, () -> Float64[], v -> (; table = v), v -> push!(v, 100.0)))
        g = Graph()
        whole, some = value!(g, :whole, T), value!(g, :some, Any)
        add!(g, whole => some, part)
        state = make(g; have = (whole,), want = (some,))(initial())
        before = deepcopy(get!(state, some))
        freeze!(state, some)
        mutate!(change!, state, whole)
        @test get!(state, some) == before
        unfreeze!(state, some)
        @test get!(state, some) != before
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
    @testset "copyto! again and again: $(T)" for (T, one, two, value, refilled) in (
            (UnitRange{Int}, 1:3, 2:4, sum, false),
            (NeverWritten, NeverWritten([1.0, 2.0]), NeverWritten([3.0, 4.0]), sum, false),
            (BitVector, trues(2), falses(2), sum, true),
            (Vector{String}, ["a", "b"], ["c", "dd"], v -> sum(length, v), true),
            (Vector{Union{Missing,Float64}}, [1.0, missing], [missing, 3.0], v -> sum(skipmissing(v)), true),
            (Diagonal{Float64,Vector{Float64}}, Diagonal([1.0, 2.0]), Diagonal([3.0, 4.0]), sum, true),
            (@NamedTuple{loc::Vector{Float64}, n::Int}, (; loc = [1.0, 2.0], n = 1), (; loc = [3.0, 4.0], n = 2), r -> r.n * sum(r.loc), true),
            (Vector{Vector{Float64}}, [[1.0, 2.0]], [[3.0, 4.0]], v -> sum(sum, v), false),
            (Vector{Float64}, [1.0, 2.0], [3.0, 4.0, 5.0], sum, false))
        g = Graph()
        s, t = value!(g, :s, T), value!(g, :t, Float64)
        add!(g, s => t, v -> Float64(value(v)))
        state_of = make(g; have = (s,), want = (t,))
        kept = deepcopy((one, two))
        destination, first_one, second = state_of(one), state_of(one), state_of(two)
        array(v) = v isa NamedTuple ? v.loc : v isa Diagonal ? v.diag : v
        copyto!(destination, first_one)
        before = array(get!(destination, s))
        for source in (second, first_one, second)
            copyto!(destination, source)
            @test isequal(get!(destination, s), get!(source, s)) && get!(destination, t) == get!(source, t)
            @test array(get!(destination, s)) !== array(get!(source, s)) || isbitstype(T)
        end
        refilled && @test array(get!(destination, s)) === before
        @test isequal((one, two), kept)
    end
    @testset "copyto! from one state and then another allocates nothing: $(T)" for (T, one, two, value) in (
            (Tuple{Float64,Int}, (1.0, 1), (2.0, 2), sum),
            (Vector{Float64}, [1.0, 2.0], [3.0, 4.0], sum),
            (@NamedTuple{loc::Vector{Float64}, n::Int}, (; loc = [1.0, 2.0], n = 1), (; loc = [3.0, 4.0], n = 2), r -> r.n * sum(r.loc)),
            (Tuple{Vector{Float64},Vector{Float64}}, ([1.0], [2.0]), ([3.0], [4.0]), p -> p[1][1] - p[2][1]),
            (@NamedTuple{pos::Vector{Float64}, mom::Vector{Float64}}, (; pos = [1.0], mom = [2.0]), (; pos = [3.0], mom = [4.0]), p -> p.pos[1] - p.mom[1]))
        g = Graph()
        s, t = value!(g, :s, T), value!(g, :t, Float64)
        add!(g, s => t, v -> Float64(value(v)))
        state_of = make(g; have = (s,), want = (t,))
        destination, first_one, second = state_of(one), state_of(one), state_of(two)
        get!(first_one, t); get!(second, t)
        bytes(destination, source) = @allocated copyto!(destination, source)
        bytes(destination, first_one); bytes(destination, second)
        @test bytes(destination, first_one) == 0 && bytes(destination, second) == 0
        @test get!(destination, s) == two && get!(destination, t) == value(two)
    end
    @testset "copyto! from a state that was given an array of the destination" begin
        g = Graph()
        h, y = value!(g, :h, Vector{Float64}), value!(g, :y, Vector{Float64})
        add!(g, h => y, h -> 2 .* h)
        twice = make(g; have = (h,), want = (y,))
        for computed in (false, true)
            source, destination = twice([1.0]), twice([5.0])
            get!(destination, y)
            set!(source, h, get!(destination, y))
            computed && get!(source, y)
            copyto!(destination, source)
            @test get!(destination, y) == [20.0] && get!(destination, h) == [10.0]
            set!(destination, h, [7.0])
            @test get!(destination, y) == [14.0]
            @test get!(source, h) == [10.0] && get!(source, y) == [20.0]
        end
        # An array that the caller gave to both is not one that the destination made.
        source, theirs = twice(ones(100)), fill(3.0, 100)
        destination = copy(source)
        set!(destination, h, theirs); set!(source, h, theirs)
        get!(destination, y); get!(source, y)
        bytes(destination, source) = @allocated copyto!(destination, source)
        bytes(destination, source); bytes(destination, source)
        @test bytes(destination, source) == 0
        @test get!(destination, h) == theirs == fill(3.0, 100) && get!(destination, y) == fill(6.0, 100)
    end
    @testset "copyto! from a state whose object holds an array of the destination: $(T)" for (T, wrap, array) in (
            (HoldsArray, HoldsArray, o -> o.entries), (Base.RefValue{Vector{Float64}}, Ref, o -> o[]),
            (Dict{Symbol,Vector{Float64}}, v -> Dict(:q => v), o -> o[:q]))
        g = Graph()
        o, h, y, z = value!(g, :o, T), value!(g, :h, Vector{Float64}), value!(g, :y, Vector{Float64}), value!(g, :z, Float64)
        add!(g, h => y, h -> 2 .* h)
        add!(g, o => z, o -> array(o)[1])
        program = make(g; have = (o, h), want = (y, z))
        source, destination = program(wrap([1.0]), [2.0]), program(wrap([3.0]), [4.0])
        get!(destination, y)
        set!(source, o, wrap(get!(destination, y)))
        get!(source, y); get!(source, z)
        copyto!(destination, source)
        @test array(get!(source, o)) == [8.0] && get!(source, z) == 8.0
        @test array(get!(destination, o)) == [8.0] && get!(destination, z) == 8.0 && get!(destination, y) == [4.0]
    end
    @testset "copyto! from a state whose $(name) holds an array of the destination" for (name, wrap, array) in (
            ("model with data", q -> ProgramWithData(prepare(doubled_number), q), o -> o.data),
            ("model with an object", q -> ProgramWithData(prepare(doubled_number), (HoldsArray(q), 1.0)), o -> o.data[1].entries),
            ("function", scaled_by, o -> o([1.0])), ("function in a tuple", q -> (scaled_by(q), 1.0), o -> o[1]([1.0])))
        g = Graph()
        o, h = value!(g, :o, typeof(wrap([1.0]))), value!(g, :h, Vector{Float64})
        y, z = value!(g, :y, Vector{Float64}), value!(g, :z, Float64)
        # A value and its gradient in one slot.
        both = value!(g, :both, Tuple{Float64,Vector{Float64}})
        add!(g, h => y, h -> 2 .* h)
        add!(g, o => z, o -> array(o)[1])
        add!(g, h => both, h -> (sum(h), 2 .* h))
        program = make(g; have = (o, h), want = (y, z, both))
        source = program(wrap([1.0]), [2.0])
        destination = copy(source)
        set!(source, o, wrap(get!(destination, h)))
        set!(source, h, [9.0])
        copyto!(destination, source)
        @test get!(source, z) == get!(destination, z) == 2.0 && get!(destination, y) == [18.0]
        # The states share it, and asking whether it holds such an array allocates nothing.
        source = program(wrap(ones(100)), ones(100))
        destination = copy(source)
        get!(source, y); get!(source, z); get!(source, both)
        bytes(destination, source) = @allocated copyto!(destination, source)
        bytes(destination, source); bytes(destination, source)
        @test bytes(destination, source) == 0
    end
    @testset "copyto! of $(name)" for (name, node) in (
            ("a node among its own children", (n = NodeWithChildren(NodeWithChildren[], [3.0]); push!(n.children, n); n)),
            ("a child that holds its parent", (n = NodeWithChildren(NodeWithChildren[], [3.0]); push!(n.children, NodeWithChildren([n], [1.0])); n)),
            ("a node in a vector of anything", (n = NodeWithAnything([], [3.0]); push!(n.around, n); n)))
        g = Graph()
        n, h = value!(g, :n, typeof(node)), value!(g, :h, Vector{Float64})
        y, z = value!(g, :y, Vector{Float64}), value!(g, :z, Float64)
        add!(g, h => y, h -> 2 .* h)
        add!(g, n => z, n -> sum(n.entries))
        program = make(g; have = (n, h), want = (y, z))
        source = program(node, [2.0])
        destination = copy(source)
        set!(source, h, [5.0])
        copyto!(destination, source)
        @test get!(destination, z) == 3.0 && get!(destination, y) == [10.0]
        # An array of the destination is found in it.
        push!(node.entries, 4.0)
        set!(source, n, typeof(node)(getfield(node, 1), get!(destination, y)))
        copyto!(destination, source)
        @test get!(source, z) == get!(destination, z) == 10.0 && get!(destination, y) == [10.0]
    end
    @testset "a vector that holds itself$(name)" for (name, wrap) in (("", identity), (", in a record", v -> (; v)))
        list = Any[[3.0]]
        push!(list, list)
        n0 = wrap(list)
        g = Graph()
        n, h = value!(g, :n, typeof(n0)), value!(g, :h, Vector{Float64})
        y, z = value!(g, :y, Vector{Float64}), value!(g, :z, Float64)
        add!(g, h => y, h -> 2 .* h)
        add!(g, n => z, n -> Float64((n isa NamedTuple ? n.v : n)[1][1]))
        program = make(g; have = (n, h), want = (y, z))
        source = program(n0, [2.0])
        destination = copy(source)
        set!(source, n, wrap(Any[get!(destination, y), list]))
        set!(source, h, [5.0])
        copyto!(destination, source)
        @test get!(source, z) == get!(destination, z) == 4.0 && get!(destination, y) == [10.0]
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
