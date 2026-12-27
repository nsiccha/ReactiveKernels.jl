# Phase 3: structural CSE, composition, plan caching.
using ReactiveKernels
using Test

@testset "Phase 3 — structural CSE (opt-in)" begin
    @testset "same cse_key + same inputs -> single computation" begin
        g = Graph()
        x = value!(g, :x, Float64); y = value!(g, :y, Float64)
        a1 = value!(g, :a1, Float64); a2 = value!(g, :a2, Float64)
        s = value!(g, :s, Float64)
        f(x, y) = x + y
        add!(g, (x, y) => a1, f; cse_key = :f)
        add!(g, (x, y) => a2, f; cse_key = :f)   # structurally identical -> aliased
        add!(g, (a1, a2) => s, (a, b) -> a + b)

        # a1 and a2 canonicalize to the same node
        @test canon_id(g, a2.id) == canon_id(g, a1.id)
        p = plan(g; have = (x, y), want = (s,))
        # only ONE `f` application survives + the sum
        @test count(r -> r.cse_key === :f, p.recipes) == 1
        ast = string(code_expr(p))
        @test count(m -> true, collect(eachmatch(r"__callables__\[", ast))) == 2  # f once, sum once
        k = prepare(p)
        @test k(2.0, 3.0) == 10.0        # a1=a2=5, s=10
    end

    @testset "without cse_key -> two independent computations" begin
        g = Graph()
        x = value!(g, :x, Float64); y = value!(g, :y, Float64)
        a1 = value!(g, :a1, Float64); a2 = value!(g, :a2, Float64)
        s = value!(g, :s, Float64)
        f(x, y) = x + y
        add!(g, (x, y) => a1, f)          # no cse_key
        add!(g, (x, y) => a2, f)
        add!(g, (a1, a2) => s, (a, b) -> a + b)
        @test canon_id(g, a2.id) != canon_id(g, a1.id)
        p = plan(g; have = (x, y), want = (s,))
        @test count(r -> r.op === f, p.recipes) == 2
    end

    @testset "typed aliases are atomic and keep producer alternatives" begin
        snapshot(g) = (
            values = copy(g.values),
            recipes = copy(g.recipes),
            producers = Dict(id => copy(rs) for (id, rs) in g.producers),
            aliases = copy(g.aliases),
            version = g.version,
        )

        for (existing_type, new_type) in ((Int, String), (String, Int))
            g = Graph()
            x = value!(g, :x, existing_type)
            existing = value!(g, :existing, existing_type)
            add!(g, x => existing, identity; cse_key = :typed)
            candidate = value(:candidate, new_type)
            before = snapshot(g)
            error = try
                add!(g, x => candidate, identity; cse_key = :typed)
                nothing
            catch err
                err
            end
            @test error isa ArgumentError
            @test occursin("position 1", sprint(showerror, error))
            @test occursin(string(existing_type), sprint(showerror, error))
            @test occursin(string(new_type), sprint(showerror, error))
            @test snapshot(g) == before
            @test !haskey(g.values, candidate.id)
        end

        g = Graph()
        x = value!(g, :x, Int)
        first = value!(g, :first, Int)
        second = value!(g, :second, Float64)
        add!(g; inputs = (x,), outputs = (first, second),
             op = x -> (x, Float64(x)), cse_key = :pair)
        new_first = value(:new_first, Int)
        new_second = value(:new_second, String)
        before = snapshot(g)
        error = try
            add!(g; inputs = (x,), outputs = (new_first, new_second),
                 op = x -> (x, string(x)), cse_key = :pair)
            nothing
        catch err
            err
        end
        @test error isa ArgumentError
        @test occursin("position 2", sprint(showerror, error))
        @test snapshot(g) == before
        @test !haskey(g.values, new_first.id)
        @test !haskey(g.values, new_second.id)

        # A valid alias may merge a value that already has a cheaper producer.
        # Reindex all recipes under the final canonical id so planning retains
        # both alternatives instead of silently selecting only the CSE target.
        g = Graph()
        x = value!(g, :x, Int)
        cheap = value!(g, :cheap, Int)
        target = value!(g, :target, Int)
        add!(g, x => cheap, x -> x + 1; cost = 0, cse_key = :cheap)
        add!(g, x => target, x -> x + 10; cost = 10, cse_key = :target)
        add!(g, x => cheap, x -> x + 10; cost = 10, cse_key = :target)
        @test ReactiveKernels.producers_of(g, cheap.id) == [1, 2]
        selected = plan(g; have = (x,), want = (cheap,))
        @test only(selected.recipes).id == 1
        @test selected.cost == 0
        @test prepare(selected)(2) == 3

        # Repeating the exact same structural output collapses without writing
        # a self-alias, which would make canon_id recurse forever.
        g = Graph()
        x = value!(g, :x, Int)
        y = value!(g, :y, Int)
        add!(g, x => y, identity; cse_key = :same)
        add!(g, x => y, identity; cse_key = :same)
        @test !haskey(g.aliases, y.id)
        @test canon_id(g, y.id) == y.id
        @test length(g.recipes) == 1
    end

    @testset "multi-output alias conflicts reject without mutation" begin
        snapshot(g) = (
            values = copy(g.values),
            recipes = copy(g.recipes),
            producers = Dict(id => copy(rs) for (id, rs) in g.producers),
            aliases = copy(g.aliases),
            version = g.version,
        )

        g = Graph()
        x = value!(g, :x, Int)
        a = value!(g, :a, Int)
        b = value!(g, :b, Int)
        add!(g; inputs = (x,), outputs = (a, b),
             op = x -> (x, x), cse_key = :crossed)
        before = snapshot(g)
        error = try
            add!(g; inputs = (x,), outputs = (b, a),
                 op = x -> (x, x), cse_key = :crossed)
            nothing
        catch err
            err
        end
        @test error isa ArgumentError
        @test occursin("cyclic", sprint(showerror, error))
        @test snapshot(g) == before

        shared = value(:shared, Int)
        before = snapshot(g)
        error = try
            add!(g; inputs = (x,), outputs = (shared, shared),
                 op = x -> (x, x), cse_key = :crossed)
            nothing
        catch err
            err
        end
        @test error isa ArgumentError
        @test occursin("conflicting", sprint(showerror, error))
        @test snapshot(g) == before
        @test !haskey(g.values, shared.id)
    end
end

@testset "Phase 3 — composition (global value identity)" begin
    # Fragment 1: standardize x -> z.  Fragment 2: z -> out.
    x = value(:x, Float64); z = value(:z, Float64)
    g1 = Graph(); add!(g1, x => z, x -> x / 2)

    out = value(:out, Float64)
    g2 = Graph(); add!(g2, z => out, z -> z + 1.0)

    g = compose(g1, g2)
    k = prepare(g; have = (x,), want = (out,))
    @test k(10.0) == 6.0                  # z=5, out=6
    # z is the same identity across fragments -> single chain
    p = plan(g; have = (x,), want = (out,))
    @test length(p.recipes) == 2
end

@testset "composition joins independently chosen alias representatives" begin
    increment(x) = x + 1
    x, a, b = value(:x, Int), value(:a, Int), value(:b, Int)
    g1, g2 = Graph(), Graph()
    add!(g1, x => a, increment; cse_key = :same)
    add!(g1, x => b, increment; cse_key = :same)
    add!(g2, x => b, increment; cse_key = :same)
    add!(g2, x => a, increment; cse_key = :same)
    aliases1, aliases2 = copy(g1.aliases), copy(g2.aliases)

    for fragments in ((g1, g2), (g2, g1))
        g = compose(fragments...)
        @test all(g.values[v.id] === v for v in (x, a, b))
        @test canon_id(g, a.id) == canon_id(g, b.id)
        p = plan(g; have = (x,), want = (a, b))
        @test length(p.recipes) == 1
        @test prepare(p)(3) == (4, 4)
        @test prepare(g; have = (a,), want = (b,))(17) == 17
    end
    @test g1.aliases == aliases1
    @test g2.aliases == aliases2
end

@testset "composition retains overlapping classes and producer alternatives" begin
    increment(x) = x + 1
    x = value(:x, Int)
    a, b, c = value(:a, Int), value(:b, Int), value(:c, Int)
    u, v = value(:u, Int), value(:v, Int)
    g1, g2 = Graph(), Graph()
    add!(g1, x => a, increment; cse_key = :first, cost = 5)
    add!(g1, x => b, increment; cse_key = :first, cost = 5)
    add!(g2, x => c, increment; cse_key = :second, cost = 2)
    add!(g2, x => b, increment; cse_key = :second, cost = 2)
    # These inputs only become equivalent when both fragments are joined.
    add!(g1, a => u, increment; cse_key = :downstream)
    add!(g2, c => v, increment; cse_key = :downstream)
    aliases1, aliases2 = copy(g1.aliases), copy(g2.aliases)

    for fragments in ((g1, g2), (g2, g1))
        g = compose(fragments...)
        @test canon_id(g, a.id) == canon_id(g, b.id) == canon_id(g, c.id)
        @test canon_id(g, u.id) == canon_id(g, v.id)
        @test length(ReactiveKernels.producers_of(g, a.id)) == 2
        p = plan(g; have = (x,), want = (a, b, c))
        @test p.cost == 2
        @test prepare(p)(3) == (4, 4, 4)
        @test prepare(g; have = (a,), want = (b, c))(17) == (17, 17)
        downstream = plan(g; have = (x,), want = (u, v))
        @test length(downstream.recipes) == 2
        @test prepare(downstream)(3) == (5, 5)
    end
    @test g1.aliases == aliases1
    @test g2.aliases == aliases2
end

@testset "Phase 3 — plan caching" begin
    g = Graph()
    x = value!(g, :x, Float64); a = value!(g, :a, Float64); b = value!(g, :b, Float64)
    add!(g, x => a, x -> x + 1.0)
    add!(g, a => b, a -> 2a)

    cache = PreparationCache()
    k1 = prepare!(cache, g; have = (x,), want = (b,))
    k2 = prepare!(cache, g; have = (x,), want = (b,))
    @test k1 === k2                       # reused
    @test length(cache) == 1
    @test k1(1.0) == 4.0

    # different signature -> new entry
    ka = prepare!(cache, g; have = (x,), want = (a,))
    @test length(cache) == 2
    @test ka(1.0) == 2.0

    # graph mutation bumps version -> old cache entry not reused
    add!(g, x => value!(g, :c, Float64), x -> x)
    k3 = prepare!(cache, g; have = (x,), want = (b,))
    @test k3 !== k1
    @test k3(1.0) == 4.0
end

# A `@kernel` inside a function is one definition however often the function
# builds it, and each build captures that call's values. Composition keeps two
# builds over other values apart (snag `compose-merges-c-19d03261`: `a` and `b`
# below were both 2, natively and in `jax_source`).
composition_literal(v) = @kernel begin
    value = v
end
composition_vector_total(w::Vector{Float64}) = @kernel begin
    total = sum(w)
end
@kernel composition_literal_reader(a, b) = begin
    s = a + 10b
end
@kernel composition_literal_shift(s, x) = begin
    t = s + x
end

@testset "composition keeps builds of one definition over other captures apart" begin
    isdefined(@__MODULE__, :rk_jax_available) || include("../packages/ReactiveKernelsJAX/test/jax_python.jl")
    rename = ReactiveKernels.rename
    literals(x, y) = compose(rename(x, :value => :a), rename(y, :value => :b),
                             composition_literal_reader)
    two, three = composition_literal(2), composition_literal(3)
    spec = literals(two, three)
    g = kernel_graph(spec)
    @test canon_id(g, spec[:a].id) != canon_id(g, spec[:b].id)
    @test prepare(spec; have = Symbol[], want = :s)() == 32
    @test prepare(literals(three, two); have = Symbol[], want = :s)() == 23
    src = string(jax_source(spec; have = Symbol[], want = :s))
    @test occursin(r"\bb = 3\b", src) && occursin(r"\b10 \* b\b", src)
    # The same composition read with an input, evaluated in Python.
    shifted = compose(spec, composition_literal_shift)
    src = jax_source(shifted; have = (:x,), want = :t, types = (; x = Float64))
    @test prepare(shifted; have = (:x,), want = :t)(0.5) == 32.5
    if !rk_jax_available()
        @test_skip false
    else
        @test rk_jax_evaluate(src, "kernel", (0.5,)).value == 32.5
    end

    # Equal captures still share one computation: one build read twice, and
    # two builds over the same number.
    for spec in (literals(two, two), literals(two, composition_literal(2)))
        g = kernel_graph(spec)
        @test canon_id(g, spec[:a].id) == canon_id(g, spec[:b].id)
        @test prepare(spec; have = Symbol[], want = :s)() == 22
    end

    # A mutable capture compares by identity: equal arrays are two values,
    # either of which may change before a call.
    w1, w2 = [1.0], [1.0]
    totals = compose(rename(composition_vector_total(w1), :total => :a),
                     rename(composition_vector_total(w2), :total => :b),
                     composition_literal_reader)
    g = kernel_graph(totals)
    @test canon_id(g, totals[:a].id) != canon_id(g, totals[:b].id)
    w2[1] = 2.0
    @test prepare(totals; have = Symbol[], want = :s)() == 21.0
end
