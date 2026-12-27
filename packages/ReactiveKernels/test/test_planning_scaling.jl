using ReactiveKernels
using Test
using Random

# Preparation must stay linear or log-linear in the size of the program, never
# quadratic: the user's standing principle, review point
# `scalable-never-quadratic` (user decision `0v0xrxl`). Planning a program used to rescan every
# recipe, or the whole selection, at every step, and plate program extraction
# walked the whole body again for every plate block; both allocated
# quadratically in the program (todo 0xis7be, a downstream application’s per-call preparation). Four
# times the program now allocates about four times as much; a quadratic step
# would allocate about sixteen times as much.

const RK = ReactiveKernels

# A forced wide graph: `n` independent two-step routes summed in a chain.
function wide_planning_graph(n)
    g = Graph()
    x = value!(g, :x, Float64)
    total = x
    for i in 1:n
        a = value!(g, Symbol(:a, i), Float64)
        b = value!(g, Symbol(:b, i), Float64)
        s = value!(g, Symbol(:s, i), Float64)
        add!(g, x => a, sin)
        add!(g, a => b, cos)
        add!(g, (total, b) => s, +)
        total = s
    end
    g, x, total
end

# The order an executable selection runs in: always the smallest ready recipe.
function smallest_ready_order(g, recipes, have)
    available = Set{RK.ValueId}(canon_id(g, v.id) for v in have)
    pending = sort!(collect(recipes); by = r -> r.id)
    order = Recipe[]
    while !isempty(pending)
        at = findfirst(r -> all(v -> canon_id(g, v.id) in available, r.inputs), pending)
        at === nothing && break
        r = popat!(pending, at)
        push!(order, r)
        union!(available, (canon_id(g, v.id) for v in r.outputs))
    end
    order
end

# A function body of `n` plate blocks, each assigning a name the body declares
# before it and the running total reads after it.
function plate_blocks_body(n)
    statements = Any[:(total = 0.0)]
    for i in 1:n
        a = Symbol(:a, i)
        push!(statements, :(local $a::Float64))
        push!(statements, RK._plate_block(Expr(:block, :($a = x * $i))))
        push!(statements, :(total = total + $a))
    end
    Expr(:function, Expr(:tuple, :x), Expr(:block, statements..., :total))
end

@testset "planning allocates linearly in the program" begin
    allocated = map((500, 2000)) do n
        g, x, total = wide_planning_graph(n)
        p = plan(g; have = (x,), want = (total,))
        @test length(p.recipes) == 3n
        @test p.recipes == smallest_ready_order(g, p.recipes, (x,))
        @allocated plan(g; have = (x,), want = (total,))
    end
    @test allocated[2] < 8 * allocated[1]
end

@testset "pruning competing producers scales with the graph" begin
    function measure(n, direct)
        g = Graph()
        source = value!(g, :source, Int)
        offsets = [value!(g, Symbol(:offset, i), Int) for i in 1:n]
        have = [source; offsets]
        if direct
            # The same deep chain is an optional input to every result.
            tail = source
            for i in 1:n
                mid = value!(g, Symbol(:mid, i), Int)
                add!(g, tail => mid, ~)
                tail = mid
            end
            want = [value!(g, Symbol(:z, i), Int) for i in 1:n]
            for (x, z) in zip(offsets, want)
                add!(g, x => z, identity)
                add!(g, (x, tail) => z, (a, _) -> a)
            end
        else
            # Each producer of the one result needs a different intermediate.
            z = value!(g, :z, Int)
            want = [z]
            for (i, offset) in enumerate(offsets)
                mid = value!(g, Symbol(:mid, i), Int)
                add!(g, (source, offset) => mid, +)
                add!(g, (mid, offset) => z, -)
            end
        end
        p = plan(g; have, want)
        @test p.cost == length(p.recipes) == (direct ? n : 2)
        @allocated plan(g; have, want)
    end
    for direct in (false, true)
        small = measure(64, direct)
        @test measure(256, direct) < 8 * small
    end
end

@testset "a plan runs its smallest ready recipe first" begin
    rng = MersenneTwister(20261108)
    for _ in 1:200
        g = Graph()
        vals = [value!(g, Symbol(:v, i), Float64) for i in 1:8]
        for _ in 1:12
            split = rand(rng, 1:7)
            ins = Tuple(vals[randperm(rng, split)[1:rand(rng, 0:min(3, split))]])
            later = vals[(split + 1):8]
            outs = Tuple(later[randperm(rng, length(later))[1:rand(rng, 1:min(2, length(later)))]])
            add!(g; inputs = ins, outputs = outs, op = identity,
                 cost = rand(rng, (0.0, 0.25, 1.0)))
        end
        have = (vals[1],)
        want = (vals[7], vals[8])
        p = try
            plan(g; have, want)
        catch e
            e isa PlanningError || rethrow()
            continue
        end
        @test p.recipes == smallest_ready_order(g, p.recipes, have)
    end
end

# A law by its mean or by the logarithm of it, whose two calls compute one value: the choice
# between the calls is no part of the search, which would try both for every term.
@kernel mean_or_log(y::Real, mu::Float64) = begin
    log_mu::Float64 = log(mu)
    @recipe mu::Float64 = exp(log_mu)
    value::Float64 = y * log_mu - exp(log_mu)
    @recipe value::Float64 = y * log(mu) - mu
end
const given_log = extract(mean_or_log; have = (:y, :log_mu), want = :value)
@kernel two_way_law(mu::Float64) = begin
    log_mu::Float64 = log(mu)
    @recipe mu::Float64 = exp(log_mu)
    logpdf(y::Real)::Float64 = begin
        lp::Float64 = given_log(y, log_mu)
        @recipe lp::Float64 = mean_or_log(y, mu)
        lp + 1.0
    end
end
@testset "terms of one law with two ways to call it: $name" for (name, before, mean) in (
        ("one mean", "m = exp(q[1])", i -> "m"),
        ("a mean of its own", "s = 2.0", i -> "exp(q[$i])"),
        ("a random walk", "m0 = q[1]", i -> "exp(m$i)"))
    function planned(n)
        kernel = Symbol(:two_way_terms_, count(!isspace, name), :_, n)
        walk(i) = name == "a random walk" ? "m$i = m$(i - 1) + q[$i]; " : ""
        terms = join(("$(walk(i))z$i = two_way_law($(mean(i))).logpdf(ys[$i])" for i in 1:n), "\n")
        Core.eval(@__MODULE__, Meta.parse("@kernel $kernel(q, ys) = begin\n$before\n$terms\nreturn " *
                                          join(("z$i" for i in 1:n), " + ") * "\nend"))
        Base.invokelatest() do
            k = getfield(@__MODULE__, kernel)
            q, ys = fill(0.1, n), fill(2.0, n)
            means = name == "one mean" ? fill(0.1, n) : name == "a random walk" ? 0.1 .* (2:(n + 1)) : q
            @test prepare(k)(q, ys) ≈ sum(ys .* means .- exp.(means) .+ 1.0)
            cut() = plan(getfield(k, :graph); have = RK.inputs(k), want = RK.outputs(k))
            cut()
            @allocated cut()
        end
    end
    # Both ways to call it in every term took 4^n steps, 2600 times as much for twice the
    # terms. The search still tries both ways inside a call for terms that share a mean, 2^n
    # steps, which shows from about 14 terms on.
    small = planned(6)
    @test planned(12) < 16 * small
end

# Independent scheduling oracle: a candidate may run after its ordinary input
# producers and every argument of a call whose body it contributes to. Scan in
# the supplied plan order, which need not be recipe-id order. With `shared`, a call
# leaves alone what its arguments are computed from, and what another code wrote (its value
# has another id): the call reads a value that is there before it is made.
function authored_order_reference(g, recipes, checks, producer; shared = false)
    from(v, r) = v isa Value && (p = get(producer, canon_id(g, v.id), nothing);
        p !== nothing && (p.id == r.id || any(u -> from(u, r), p.inputs)))
    emitted = Set{Int}()
    pending = copy(recipes)
    ordered = Recipe[]
    while !isempty(pending)
        at = findfirst(pending) do r
            ready(v) = !(v isa Value) || begin
                p = get(producer, canon_id(g, v.id), nothing)
                p === nothing || p.id == r.id || p.id in emitted
            end
            all(ready, r.inputs) || return false
            all(checks) do c
                c.f isa RK._AuthoredCallCheck || return true
                same(v, o) = shared ? v.id == o.id : canon_id(g, v.id) == canon_id(g, o.id)
                in_body = any(o -> any(v -> same(v, o), c.f.body), r.outputs) &&
                          !(shared && any(a -> from(a, r), c.args))
                !in_body || all(ready, c.args)
            end
        end
        at === nothing && return nothing
        r = popat!(pending, at)
        push!(ordered, r)
        push!(emitted, r.id)
    end
    ordered
end

authored_order_check(body, args) = RK.InputCheck(first(body).id,
    RK._AuthoredCallCheck{Tuple{},()}(Tuple(body)), Tuple(args))

@testset "authored call ordering preserves plan priority and dependency semantics" begin
    rng = MersenneTwister(20261203)
    completed = shared = stalled = 0
    for trial in 1:200
        g = Graph()
        vals = [value!(g, Symbol(:v, i), Float64) for i in 1:10]
        alias = value!(g, :alias, Float64)
        g.aliases[alias.id] = vals[4].id
        # Sparse ids, repeated operands and multi-output producers must not
        # become selection indices or release one dependency several times.
        recipes = Recipe[]
        for i in 2:10
            inputs = Tuple(rand(rng, vals[1:(i - 1)], rand(rng, 0:3)))
            outputs = iseven(i) ? (vals[i], vals[i]) : (vals[i],)
            push!(recipes, Recipe(10i, inputs, outputs, identity, 1.0, nothing, false))
        end
        shuffle!(rng, recipes)
        producer = Dict(canon_id(g, o.id) => r for r in recipes for o in r.outputs)
        checks = RK.InputCheck[]
        for _ in 1:rand(rng, 1:5)
            body = rand(rng, [vals[2:end]; alias], rand(rng, 1:3))
            args = (rand(rng, [vals; alias], rand(rng, 0:3))..., 1.0)
            push!(checks, authored_order_check(body, args))
        end
        snapshot = copy(recipes)
        expected = authored_order_reference(g, recipes, checks, producer)
        if expected === nothing
            expected = authored_order_reference(g, recipes, checks, producer; shared = true)
            shared += expected !== nothing
        end
        if expected === nothing
            stalled += 1
            @test_throws PlanningError("authored call argument dependencies are cyclic") begin
                RK._authored_call_order(g, recipes, checks, producer)
            end
        else
            completed += 1
            @test RK._authored_call_order(g, recipes, checks, producer) == expected
        end
        @test recipes == snapshot
        @test RK._authored_call_order(g, recipes, (), producer) === recipes
    end
    @test completed > shared > 0
    @test stalled > 0

    g = Graph()
    a, b, c = (value!(g, name, Float64) for name in (:a, :b, :c))
    recipes = [Recipe(30, (), (a,), identity, 1.0, nothing, false),
               Recipe(10, (), (b,), identity, 1.0, nothing, false),
               Recipe(20, (), (c,), identity, 1.0, nothing, false)]
    producer = Dict(o.id => r for r in recipes for o in r.outputs)
    check = authored_order_check((a,), (b, b))
    @test RK._authored_call_order(g, recipes, (check,), producer) == recipes[[2, 1, 3]]
    @test isempty(RK._authored_call_order(g, Recipe[], (check,), producer))
end

@testset "plate program extraction allocates linearly in the body" begin
    program_call(arg) = arg isa Expr && arg.head === :(=) && arg.args[2] isa Expr &&
        arg.args[2].head === :call && first(arg.args[2].args) isa RK._PlateProgram
    allocated = map((250, 1000)) do n
        ast = plate_blocks_body(n)
        extracted = RK._extract_plate_programs(ast)
        calls = filter(program_call, extracted.args[2].args)
        @test length(calls) == n
        # Each program declares again the name the body declared before it.
        program = first(first(calls).args[2].args)
        @test first(program.ast.args[2].args) == :(local a1::Float64)
        @allocated RK._extract_plate_programs(ast)
    end
    @test allocated[2] < 8 * allocated[1]
end

using ReactiveKernelsDistributionKernels: DistributionKernelSources as ScalingLaws

# One kernel summing the log densities of `n` scalar `normal` priors.
function law_priors_kernel(n)
    name = Symbol(:law_priors_, n)
    lps = [Symbol(:lp, i) for i in 1:n]
    calls = [:($(lps[i]) = ScalingLaws.normal($(Float64(i)), 2.0).logpdf(u[$i])) for i in 1:n]
    Core.eval(@__MODULE__, :(@kernel $name(u::Vector{Float64}) = begin
        $(calls...)
        total = +($(lps...))
        return total
    end))
    Base.invokelatest(getglobal, @__MODULE__, name)
end

@testset "one want over many guarded law calls" begin
    # Each `normal(...).logpdf` call checks its arguments through private
    # call boundaries and has more than one route to its density. The
    # boundaries' synthesized reverse edges closed cycles of cost 0, the one
    # want reads every prior through recipes no other recipe can replace, and
    # each check scanned the whole selection: doubling the calls from 3 to 6
    # allocated 92 times as much, and twelve calls took seconds
    # (snag cpp-entry-emit-t-818b3d71). Each prior is now searched alone.
    function measure(n; run = false)
        spec = law_priors_kernel(n)
        @test plan(spec; want = :total).cost == 8n + 1
        if run
            u = collect(0.5:0.5:(0.5n))
            reference = sum(-0.5 * log(2π) - log(2.0) - 0.5 * ((u[i] - i) / 2.0)^2 for i in 1:n)
            @test Base.invokelatest(prepare(spec), u) ≈ reference
        end
        @allocated plan(spec; want = :total)
    end
    small = measure(3; run = true)
    linear = measure(6; run = true) < 3 * small
    @test linear
    # Only a linear search reaches these sizes in time.
    linear && @test measure(48) < 8 * measure(12)
end

# `n` priors, each with two routes of equal cost to its log density, summed
# with one likelihood term that reads every prior. The term has a second
# route that reads it back from its own packed record, as a model's pointwise
# likelihood term can be read back from the pointwise record.
function read_back_priors_graph(n)
    g = Graph()
    xs = [value!(g, Symbol(:x, i), Float64) for i in 1:n]
    ps = [value!(g, Symbol(:p, i), Float64) for i in 1:n]
    lps = [value!(g, Symbol(:lp, i), Float64) for i in 1:n]
    for i in 1:n
        a = value!(g, Symbol(:a, i), Float64)
        b = value!(g, Symbol(:b, i), Float64)
        add!(g, xs[i] => ps[i], exp)
        add!(g, ps[i] => a, log)
        add!(g, ps[i] => b, sqrt)
        add!(g, (ps[i], a) => lps[i], -)
        add!(g, (ps[i], b) => lps[i], (p, b) -> p - 2 * log(b))
    end
    level = value!(g, :level, Float64)
    term = value!(g, :term, Float64)
    packed = value!(g, :packed, Tuple{Float64})
    total = value!(g, :total, Float64)
    add!(g, Tuple(ps) => level, +)
    add!(g, level => term, abs2)
    add!(g, term => packed, tuple)
    add!(g, packed => term, only)
    add!(g, (term, lps...) => total, +)
    g, xs, total
end

@testset "independent priors behind a term with a read-back route" begin
    # The read-back route cannot make the term first, so the term has one
    # producer and every prior is searched alone. Counting that route as a
    # choice joined all priors in one search, which tried every combination
    # of their equal routes: about four times as many nodes per Beta prior in
    # a BRM model (snag planner-search-e-ebb6f112).
    function measure(n)
        g, xs, total = read_back_priors_graph(n)
        p = plan(g; have = xs, want = (total,))
        @test p.cost == length(p.recipes) == 3n + 3
        @test !any(r -> r.op === only, p.recipes)
        @allocated plan(g; have = xs, want = (total,))
    end
    measure(2)
    linear = measure(12) < 4 * measure(6)
    @test linear
    # Only a search split by prior reaches these sizes in time.
    linear && @test measure(48) < 8 * measure(12)
end
