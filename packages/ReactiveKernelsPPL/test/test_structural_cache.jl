using ReactiveKernels, ReactiveKernelsPPL, Test

# `bind_data` computes the analyses a plan's structure decides alone (which
# definitions are module data, which inputs are model-level, array axes,
# the structure checks) once per structure, so rebinding one lowering to
# many designs costs each design's data work (snag rkppl-bind-data-deb7f5e5:
# a 70-statement BRM program bound in about 8.5 ms whatever the data size).
# The cache is internal; these tests pin that a cached binding equals an
# uncached one, that rebinding adds no analyses, that keys are exact, that a
# binding computes a value of a column once, that the axes of a bound value
# are walked once per structure and data facts, and that the cache lives
# only as long as its lowering.

const _SCACHE = ReactiveKernelsPPL

ReactiveKernels.@kernel _scache_positions(values, pool) = begin
    positions = ReactiveKernels.plate(values) do v
        Int(findfirst(isequal(v), pool))
    end
    return positions
end
_scache_center(x) = x .- sum(x) / length(x)

const _SCACHE_MODEL = @rkppl begin
    a ~ Normal(0, 1)
    s ~ Exponential(1)
    z[1:2] .~ Normal.(0, 1)
    gi = _scache_positions(g, [1, 2])
    xc = _scache_center(x)
    X = hcat(ones(length(x)), xc)
    b[axes(X, 2)] .~ Normal.(0, 1)
    mu = a .+ X * b .+ z[gi]
    y .~ Normal.(mu, s)
end

_scache_design(n) = (; x = collect(range(-1.0, 1.0; length = n)),
    g = [isodd(i) ? 1 : 2 for i in 1:n], y = 0.1 .* (1:n) .- 0.3)
_scache_without_y(d) = (; x = d.x, g = d.g)
_scache_lower(d) = lower_rkppl(_SCACHE_MODEL, d; conditioned = (:y,))
# The same binding without the cache: outside `bind_data`'s scope every
# analysis computes afresh.
_scache_uncached(plan, d) = _SCACHE._bind_data_latest(plan, Dict{Symbol,Any}(pairs(d)))
_scache_program(b) = kernel_expr(b, assign_layout(b))
_scache_entries(plan) = _SCACHE._structural_cache(plan).entries
_scache_kernel_entries(plan) =
    count(k -> k isa Tuple && first(k) === :prepared_kernel, keys(_scache_entries(plan)))

@testset "structural cache: a cached binding equals an uncached one" begin
    unbound = _scache_lower(_scache_design(4))
    for n in (3, 8, 50)
        d = _scache_design(n)
        b, r = bind_data(unbound, d), _scache_uncached(unbound, d)
        @test _scache_program(b) == _scache_program(r)
        @test isequal(b.columns, r.columns)
        @test b.n_obs == r.n_obs == n
        @test b.roles == r.roles
        # Rebinding a bound plan reads its structure too.
        @test _scache_program(bind_data(b, _scache_design(n + 1))) ==
            _scache_program(_scache_uncached(r, _scache_design(n + 1)))
        # The data-only kernel call evaluates on this design's data.
        @test b.columns[:gi] == d.g
        @test b.columns[:xc] ≈ d.x .- sum(d.x) / n
    end
    # A design without the response is another set of column names.
    d = _scache_without_y(_scache_design(6))
    b, r = bind_data(unbound, d), _scache_uncached(unbound, d)
    @test _scache_program(b) == _scache_program(r)
    @test !haskey(b.columns, :y) || b.columns[:y] isa _SCACHE._Absent
end

@testset "rebinding reuses the map for the same ordered levels" begin
    source = quote
        c[levels(g)] .~ Normal.(0, 2)
        s ~ Exponential(1)
        mu = c[g]
        y .~ Normal.(mu, s)
    end
    plan = lower_rkppl(source, (:g, :y); conditioned = (:y,))
    bind_levels(g) = bind_data(plan, (; g, y = zeros(length(g)))).levelmaps
    first_maps = bind_levels([1, 2, 3])
    @test only(bind_levels([1, 2, 3, 4])).values == [1, 2, 3, 4]
    @test only(bind_levels([2, 3, 4])).values == [2, 3, 4]
    @test bind_levels([1, 1, 2, 3]) === first_maps
    @test only(first_maps).values == [1, 2, 3]
end

@testset "structural cache: rebinding adds no analyses" begin
    unbound = _scache_lower(_scache_design(4))
    first_bound = bind_data(unbound, _scache_design(5))
    entries = length(_scache_entries(unbound))
    @test entries > 0
    for n in (2, 9, 40)
        b = bind_data(unbound, _scache_design(n))
        # The fields binding rebuilds are the earlier binding's objects.
        @test _SCACHE._structure_fields(b) === _SCACHE._structure_fields(first_bound)
    end
    @test length(_scache_entries(unbound)) == entries
    # The data-only kernel is prepared once for the lowering.
    @test _scache_kernel_entries(unbound) == 1
    # Outside `bind_data` nothing is cached: lowering fills its tables as
    # it goes.
    @test !_SCACHE._structural_enabled()
end

@testset "structural cache: the check recomputes every hit" begin
    unbound = _scache_lower(_scache_design(4))
    _SCACHE._STRUCTURAL_CACHE_CHECK[] = true
    try
        for n in (3, 7, 3)
            @test bind_data(unbound, _scache_design(n)) isa _SCACHE.StructuralPlan
        end
        # Positive control: a stale entry fails the check.
        cache = _scache_entries(unbound)
        stale = [k for k in keys(cache) if k isa Tuple && first(k) isa Tuple &&
            first(first(k)) === :module_data_names]
        @test !isempty(stale)
        foreach(k -> cache[k] = Set([:not_a_definition]), stale)
        @test_throws ErrorException bind_data(unbound, _scache_design(5))
        empty!(cache)
        @test bind_data(unbound, _scache_design(5)) isa _SCACHE.StructuralPlan
    finally
        _SCACHE._STRUCTURAL_CACHE_CHECK[] = false
    end
end

@testset "structural cache: concurrent binds of one lowering" begin
    unbound = _scache_lower(_scache_design(4))
    sizes = 3:12
    tasks = [Threads.@spawn(bind_data(unbound, _scache_design(n))) for n in sizes]
    for (n, t) in zip(sizes, tasks)
        b = fetch(t)
        r = _scache_uncached(unbound, _scache_design(n))
        @test _scache_program(b) == _scache_program(r)
        @test isequal(b.columns, r.columns)
    end
end

# Validation walks a plan's expressions once per structure and tests the
# bound values at its leaves on every binding (snag rkppl-bind-data-96ae5ee3).
# Each model below binds valid data first, so the walk is cached, then a
# design whose values break one leaf: the warm binding fails exactly as an
# uncached one.
_scache_error(f) = try
    f()
    nothing
catch e
    e isa ContractValidationError || rethrow()
    sprint(showerror, e)
end

const _SCACHE_LEAVES = [
    # A positional gather from an array value: integer positions in range.
    (@rkppl(begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        zeta ~ Dirichlet([1.0, 2.0])
        cum = cumsum(vcat(0.0, zeta))
        m = cum[c]
        y .~ Normal.(a .+ b .* m, 1.0)
    end), (; c = [1, 2, 3, 1], y = [0.1, 0.2, 0.3, 0.4]),
        [(; c = [1, 2, 5, 1], y = [0.1, 0.2, 0.3, 0.4]) => "outside 1:3",
         (; c = [1.0, 2.0, 3.0, 1.0], y = [0.1, 0.2, 0.3, 0.4]) => "does not hold integers"]),
    # A gather on a levels axis: every index value is one of its labels.
    (@rkppl(begin
        s ~ Exponential(1)
        z[levels(h)] .~ Normal.(0, s)
        mu = z[g]
        y .~ Normal.(mu, 1.0)
    end), (; h = ["a", "b"], g = ["a", "b", "a"], y = [0.1, 0.2, 0.3]),
        [(; h = ["a", "b"], g = ["a", "c", "a"], y = [0.1, 0.2, 0.3]) => "not a label"]),
    # Elementwise math over a column: a numeric column.
    (@rkppl(begin
        a ~ Normal(0, 1)
        lx = log.(x .+ 3)
        y .~ Normal.(a .+ lx, 1.0)
    end), (; x = [0.1, 0.2, 0.3], y = [0.1, 0.2, 0.3]),
        [(; x = ["p", "q", "r"], y = [0.1, 0.2, 0.3]) => "not numeric"]),
    # An `ifelse` condition column: Bool.
    (@rkppl(begin
        a ~ Normal(0, 1)
        m = ifelse.(flag, x, 0.0)
        y .~ Normal.(a .+ m, 1.0)
    end), (; flag = [true, false, true], x = [0.1, 0.2, 0.3], y = [0.1, 0.2, 0.3]),
        [(; flag = [1, 0, 1], x = [0.1, 0.2, 0.3], y = [0.1, 0.2, 0.3]) => "must be Bool"]),
    # A literal position of a declared array: inside its data-sized axis.
    (@rkppl(begin
        z[1:K] .~ Normal.(0, 1)
        t = z[3]
        y .~ Normal.(t, 1.0)
    end), (; K = 3, y = [0.1, 0.2]),
        [(; K = 2, y = [0.1, 0.2]) => "out of bounds"]),
]

@testset "structural cache: a rebinding runs every data check" begin
    for (model, good, bads) in _SCACHE_LEAVES
        unbound = lower_rkppl(model, good; conditioned = (:y,))
        @test bind_data(unbound, good) isa _SCACHE.StructuralPlan
        for (bad, fragment) in bads
            warm = _scache_error(() -> bind_data(unbound, bad))
            @test warm !== nothing && occursin(fragment, warm)
            @test warm == _scache_error(() -> _scache_uncached(unbound, bad))
            # The valid design still binds after the failure.
            @test bind_data(unbound, good) isa _SCACHE.StructuralPlan
        end
    end
end

# The axes of a value on a bound plan follow from the plan's expressions and,
# at the leaves, from facts of the bound data (a column's axes, a level
# count). Validation asks for a location's axes three times per binding, and
# each time walked its whole expression (snag rkppl-bind-data-c8dac791: most
# of a binding of a 13-term BRM program). A walk now runs once per structure
# and per value of the facts it read; a later binding reads those facts again
# and takes the recorded axes when they are equal.
_scache_fact_memos(plan) =
    [v for v in values(_scache_entries(plan)) if v isa _SCACHE._DataFactMemo]
_scache_bound_axes(b, name) = _SCACHE._value_axes(b, name; data_axes = true)

@testset "structural cache: bound axes once per structure and data facts" begin
    unbound = _scache_lower(_scache_design(4))
    bind_data(unbound, _scache_design(5))
    memos = _scache_fact_memos(unbound)
    @test !isempty(memos)
    recorded() = [length(m.results) for m in memos]
    first_design = recorded()
    @test sum(first_design) > 0
    # The same facts again: every analysis is read from its record.
    bind_data(unbound, _scache_design(5))
    @test recorded() == first_design
    @test length(_scache_fact_memos(unbound)) == length(memos)
    # Another row count is another value of a fact: one more record, kept
    # beside the first, so designs of both sizes read theirs from then on.
    bind_data(unbound, _scache_design(9))
    two_designs = recorded()
    @test all(two_designs .>= first_design) && sum(two_designs) > sum(first_design)
    for n in (5, 9, 5, 9)
        bind_data(unbound, _scache_design(n))
    end
    @test recorded() == two_designs
    @test length(_scache_fact_memos(unbound)) == length(memos)
    # Each analysis keeps a bounded number of records.
    for n in 10:(12 + _SCACHE._DATA_FACT_RESULTS)
        bind_data(unbound, _scache_design(n))
    end
    @test maximum(recorded()) == _SCACHE._DATA_FACT_RESULTS
    # The recorded axes are the ones a walk computes, for every definition
    # and for designs read from a record or not.
    for n in (5, 9, 30, 9)
        b = bind_data(unbound, _scache_design(n))
        for d in _SCACHE._definitions(b)
            walked = _scache_bound_axes(b, d.name)
            cached = _SCACHE._with_structural_cache(() -> _scache_bound_axes(b, d.name))
            @test isequal(cached, walked)
            # A caller owns its result.
            cached === nothing || @test cached !==
                _SCACHE._with_structural_cache(() -> _scache_bound_axes(b, d.name))
        end
    end
    # The location's rows are among the recorded axes.
    bind_data(unbound, _scache_design(7))
    @test any(m -> any(r -> last(r) == Any[7], m.results), _scache_fact_memos(unbound))
end

# A location that reads one definition through each of its terms
# (`b[g, 1] .+ b[g, 2] .* x .+ …`, the shape of a varying-effects block)
# walked that definition once per term. A recorded walk now keeps the
# definitions it has walked, so a first binding of a row count walks each once.
_scache_mentions(ex, name::Symbol) = ex === name ? 1 :
    ex isa Expr ? sum(a -> _scache_mentions(a, name), ex.args; init = 0) : 0

@testset "structural cache: a walk reads a definition's axes once" begin
    model = @rkppl begin
        s ~ Exponential(1)
        z[levels(g), 1:3] .~ Normal.(0, 1)
        b = 2 .* z
        r = b[g, 1] .+ b[g, 2] .* x .+ b[g, 3] .* w
        mu = exp.(r)
        y .~ Normal.(mu, s)
    end
    data(n) = (; g = [isodd(i) ? "a" : "b" for i in 1:n], x = collect(1.0:n),
        w = collect(2.0:(n + 1)), y = zeros(n))
    unbound = lower_rkppl(model, data(4); conditioned = (:y,))
    bound = bind_data(unbound, data(4))
    definitions = collect(_SCACHE._definitions(bound))
    walk(name) = _SCACHE._declared_dims(_SCACHE._value_metadata(bound, name,
        Set{Symbol}(); data_axes = true))
    # A recorded walk of `name`: its axes and the definitions it kept.
    recorded(name) = _SCACHE._with_structural_cache() do
        _SCACHE._data_facts(bound, (:walked_definitions_probe, name)) do
            (walk(name), copy(_SCACHE._data_facts_scratch()[:walked_definitions]))
        end
    end
    # A definition that reads another in three terms holds it once.
    reads = [(d.name, inner.name) for d in definitions for inner in definitions
        if _scache_mentions(d.expr, inner.name) >= 3]
    @test !isempty(reads)
    for (outer, inner) in reads
        dims, walked = recorded(outer)
        @test isequal(dims, walk(outer)) && dims == Any[4]
        @test length(walked[(inner, true, false, false)]) == 1
    end
    # Recorded axes, kept definitions included, equal their recomputation.
    _SCACHE._STRUCTURAL_CACHE_CHECK[] = true
    try
        for n in (4, 7)
            @test bind_data(unbound, data(n)) isa _SCACHE.StructuralPlan
        end
    finally
        _SCACHE._STRUCTURAL_CACHE_CHECK[] = false
    end
end

@testset "structural cache: the check recomputes recorded axes" begin
    unbound = _scache_lower(_scache_design(4))
    bind_data(unbound, _scache_design(5))
    _SCACHE._STRUCTURAL_CACHE_CHECK[] = true
    try
        for n in (5, 8, 5)
            @test bind_data(unbound, _scache_design(n)) isa _SCACHE.StructuralPlan
        end
        # Positive control: a record whose result is stale fails the check.
        memos = [m for m in _scache_fact_memos(unbound) if !isempty(m.results)]
        @test !isempty(memos)
        for m in memos
            m.results = [(facts, Any[:stale]) for (facts, _) in m.results]
        end
        @test_throws ErrorException bind_data(unbound, _scache_design(5))
        empty!(_scache_entries(unbound))
        @test bind_data(unbound, _scache_design(5)) isa _SCACHE.StructuralPlan
    finally
        _SCACHE._STRUCTURAL_CACHE_CHECK[] = false
    end
end

# A fact may fail to read (a declared axis the data cannot size) or differ so
# that the axes no longer agree. Each model binds valid data first, so its
# axes are recorded, then a design that breaks one: the warm binding fails
# exactly as an uncached one, and the valid design still binds.
const _SCACHE_FACTS = [
    # A location whose rows do not broadcast with the response's.
    (@rkppl(begin
        a ~ Normal(0, 1)
        lx = log.(x .+ 3)
        mu = a .+ lx
        y .~ Normal.(mu, 1.0)
    end), (; x = [0.1, 0.2, 0.3], y = [0.1, 0.2, 0.3]),
        [(; x = [0.1, 0.2], y = [0.1, 0.2, 0.3]) => "broadcast"]),
    # A declared axis whose size the data make negative.
    (@rkppl(begin
        z[1:length(levels(g)) - 2] .~ Normal.(0, 1)
        t = sum(z)
        y .~ Normal.(t, 1.0)
    end), (; g = ["a", "b", "c"], y = [0.1, 0.2]),
        [(; g = ["a"], y = [0.1, 0.2]) => "negative size"]),
    # A scale with the rows of another column than the location's.
    (@rkppl(begin
        a ~ Normal(0, 1)
        mu = a .+ x
        sd = exp.(w)
        y .~ Normal.(mu, sd)
    end), (; x = [0.1, 0.2, 0.3], w = [0.0, 0.1, 0.2], y = [0.1, 0.2, 0.3]),
        [(; x = [0.1, 0.2, 0.3], w = [0.0, 0.1], y = [0.1, 0.2, 0.3]) => "broadcast"]),
]

@testset "structural cache: a rebinding reads every data fact" begin
    for (model, good, bads) in _SCACHE_FACTS
        unbound = lower_rkppl(model, good; conditioned = (:y,))
        @test bind_data(unbound, good) isa _SCACHE.StructuralPlan
        @test !isempty(_scache_fact_memos(unbound))
        for (bad, fragment) in bads
            warm = _scache_error(() -> bind_data(unbound, bad))
            @test warm !== nothing && occursin(fragment, warm)
            @test warm == _scache_error(() -> _scache_uncached(unbound, bad))
            @test bind_data(unbound, good) isa _SCACHE.StructuralPlan
        end
    end
end

# A response that holds one array per index is checked on a plan narrowed to
# each index. Nothing recorded for such a plan is read again, so its axes are
# walked without a record: a rebinding adds no recorded analysis per index.
# (The testset "an absent response's per-index operands validate" below pins
# that a cell whose data do not fit still fails.)
@testset "structural cache: a narrowed cell plan records no axes" begin
    src = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(a .+ x[i], s)
        end
    end
    x = [collect(range(0.0, 1.0; length = 2 + i % 3)) for i in 1:12]
    fit = Dict{Symbol,Any}(:x => x, :y => [zeros(length(v)) for v in x])
    plan = lower_rkppl(src, fit; conditioned = (:y,), mod = @__MODULE__)
    bound = bind_data(plan, fit)
    recorded = length(_scache_fact_memos(plan))
    for _ in 1:3
        bind_data(plan, fit)
    end
    @test length(_scache_fact_memos(plan)) == recorded
    @test recorded < length(x)
    reference = _scache_uncached(plan, fit)
    @test isequal(bound.columns, reference.columns)
    @test _scache_program(bound) == _scache_program(reference)
end

# A response holding one array per index is checked one index at a time, on
# the plan narrowed to that index. That narrowed structure is the same at every
# index and in every binding, so its analyses are computed once. Before, each
# index of each binding added four entries keyed by fields nothing read again:
# 160 more per binding of 40 indices, and with 1,100 indices the cache started
# over on every binding (todo 0qhsjnc). The check recomputes every hit, so an
# analysis one index shares with another must equal its own.
@testset "structural cache: a response holding arrays adds no analyses per index" begin
    src = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(a .+ x[i], s)
        end
    end
    _SCACHE._STRUCTURAL_CACHE_CHECK[] = true
    try
        counts = map((3, 40)) do n
            x = [collect(range(0.0, 1.0; length = 2 + i % 3)) for i in 1:n]
            fit = Dict{Symbol,Any}(:x => x, :y => [zeros(length(v)) for v in x])
            plan = lower_rkppl(src, fit; conditioned = (:y,), mod = @__MODULE__)
            bind_data(plan, fit)
            entries = length(_scache_entries(plan))
            for _ in 1:3
                bind_data(plan, fit)
            end
            @test length(_scache_entries(plan)) == entries
            entries
        end
        @test counts[1] == counts[2]
    finally
        _SCACHE._STRUCTURAL_CACHE_CHECK[] = false
    end
end

# A layout holds one label per packed coordinate. Those of a declared array
# or vector are made from its name and shape, so the layout keeps that
# recipe and builds the labels when they are first read: reading parameter
# shapes or generating the program builds none (snag rkppl-bind-data-c8dac791:
# 42 of 58 layout samples on a 515-coordinate program built labels).
@testset "layout labels are built when first read" begin
    source = quote
        s ~ Exponential(1)
        v[1:4] .~ Normal.(0, 1)
        B[1:2, 1:3] .~ Normal.(0, 1)
        p ~ Dirichlet([1.0, 2.0, 3.0])
        y .~ Normal.(sum(v) + sum(B) + p[1], s)
    end
    data = (; y = [0.1, 0.2])
    bound = bind_data(lower_rkppl(source, data; conditioned = (:y,)), data)
    layout = assign_layout(bound)
    recipes = [getfield(e, :labels) for e in layout.entries
        if getfield(e, :labels) isa _SCACHE._IndexedLabels]
    @test length(recipes) == 3
    built() = count(r -> (@atomic r.labels) !== nothing, recipes)
    @test built() == 0
    @test [r.shape for r in parameter_metadata(layout)] == [(), (3,), (4,), (2, 3)]
    @test kernel_expr(bound, layout) isa Expr
    @test constrain(layout, zeros(layout.total)) isa NamedTuple
    @test built() == 0
    entry(name) = only(e for e in layout.entries if e.name === name)
    # To a reader they are the labels a layout always held.
    @test entry(:v).labels == [Symbol("v.", i) for i in 1:4]
    @test entry(:B).labels == [Symbol("B.", i, ".", j) for j in 1:3 for i in 1:2]
    @test entry(:p).labels == [Symbol("p.1"), Symbol("p.2")]
    @test entry(:v).labels isa Vector{Symbol}
    @test entry(:v).labels === entry(:v).labels
    @test built() == 3
    @test coordinate_names(layout) == [:s; entry(:p).labels; entry(:v).labels; entry(:B).labels]
    # A copy of the layout reads equal labels of its own.
    copied = deepcopy(layout)
    @test [e.labels for e in copied.entries] == [e.labels for e in layout.entries]
end

# Keys hold a column table's names (and value types) as an interned id, not
# a sorted tuple built per key (snag bind-data-per-de-d92f13be).
@testset "structural cache: signature ids are exact" begin
    cache = _SCACHE._StructuralCache()
    t1 = Dict{Symbol,Any}(:a => 1.0, :b => [1, 2])
    t2 = Dict{Symbol,Any}(:b => [3, 4, 5], :a => 2.0)
    t3 = Dict{Symbol,Any}(:a => 1, :b => [1, 2])
    @test _SCACHE._types_id(cache, t1) == _SCACHE._types_id(cache, t2)
    @test _SCACHE._types_id(cache, t1) != _SCACHE._types_id(cache, t3)
    @test _SCACHE._types_id(cache, t1) != _SCACHE._types_id(cache, Dict{Symbol,Any}(:a => 1.0))
    r1 = Dict(:a => :data, :b => :response)
    roles(r) = _SCACHE._table_id(cache, r, :roles, identity)
    @test roles(r1) == roles(Dict(:b => :response, :a => :data))
    @test roles(r1) != roles(Dict(:a => :predictor, :b => :response))
    @test roles(r1) != _SCACHE._types_id(cache, Dict{Symbol,Any}(:a => 1.0, :b => [1, 2]))
    @test _SCACHE._names_id(cache, keys(t3)) == _SCACHE._names_id(cache, Set([:b, :a]))
    @test _SCACHE._names_id(cache, Set([:a])) != _SCACHE._names_id(cache, Set([:a, :b]))
    # Signatures that share a hash keep their own ids: the stored signature
    # decides.
    key = (:probe, UInt(7), 1)
    id = _SCACHE._signature_id(==(:x), () -> :x, cache, key)
    @test _SCACHE._signature_id(==(:x), () -> :x, cache, key) == id
    @test _SCACHE._signature_id(==(:y), () -> :y, cache, key) ∉ (id, nothing)
end

@testset "structural cache: a binding computes a column's value once" begin
    calls = Ref(0)
    col = ["b", "a", "b"]
    levels_of(c) = () -> (calls[] += 1; sort!(unique(c)))
    # Outside a binding every call computes.
    @test _SCACHE._bind_memo(levels_of(col), :levels, col) == ["a", "b"]
    @test _SCACHE._bind_memo(levels_of(col), :levels, col) == ["a", "b"]
    @test calls[] == 2
    calls[] = 0
    other = copy(col)
    _SCACHE._with_bind_memo() do
        @test _SCACHE._bind_memo(levels_of(col), :levels, col) == ["a", "b"]
        @test _SCACHE._bind_memo(levels_of(col), :levels, col) == ["a", "b"]
        # Another column, equal or not, has its own value.
        @test _SCACHE._bind_memo(levels_of(other), :levels, other) == ["a", "b"]
    end
    @test calls[] == 2
    # Each binding starts afresh.
    _SCACHE._with_bind_memo(() -> _SCACHE._bind_memo(levels_of(col), :levels, col))
    @test calls[] == 3
end

# An absent response holding one array per index is sized from the arrays
# its cells read; its operands still validate, whether each index's array
# has its cell's axes (read as it is) or broadcasts into them.
@testset "structural cache: an absent response's per-index operands validate" begin
    src = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] .~ censored.(Normal.(a .+ x[i], s), lo[i], Inf)
        end
    end
    x = [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]]
    fit = Dict{Symbol,Any}(:x => x, :y => [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]],
        :lo => [[-1.0, -1.0], [-1.0], fill(-1.0, 3)])
    plan = lower_rkppl(src, fit; conditioned = (:y,), mod = @__MODULE__)
    bind_data(plan, fit)
    for lo in ([[-1.0, -0.5], [-1.0], [-1.0, -2.0, -1.0]], [[-1.0], [-1.0], [-2.0]])
        d = Dict{Symbol,Any}(:x => x, :lo => lo)
        b, r = bind_data(plan, d), _scache_uncached(plan, d)
        @test b.columns[:y] isa _SCACHE._Absent
        @test isequal(b.columns, r.columns)
        @test _scache_program(b) == _scache_program(r)
        bad = [copy(c) for c in lo]
        bad[2][1] = NaN
        @test_throws "finite numerics" bind_data(plan, Dict{Symbol,Any}(:x => x, :lo => bad))
    end
end

@noinline function _scache_dropped_lowering()
    plan = _scache_lower(_scache_design(5))
    bind_data(plan, _scache_design(7))
    return WeakRef(plan.assignments)
end

@testset "structural cache: lives as long as its lowering" begin
    ref = _scache_dropped_lowering()
    GC.gc(true)
    GC.gc(true)
    @test ref.value === nothing
end

# The types Julia holds for the analysis `f` in the compiled and inferred
# instances of the four helpers that take one, and of the keyword bodies it
# generates for two of them (named `#helper#N`).
function _scache_analysis_types()
    types = Set{Any}()
    for name in names(_SCACHE; all = true)
        occursin(r"^#?_(structural|structural_set|analysis|data_facts)(#\d+)?$",
            string(name)) || continue
        for m in methods(getfield(_SCACHE, name))
            position = findfirst(==(:f), Base.method_argnames(m))
            position === nothing && continue
            for instance in Base.specializations(m)
                push!(types, Base.unwrap_unionall(instance.specTypes).parameters[position])
            end
        end
    end
    return types
end

# Analyses call one another through `_structural`. Inference that follows an
# analysis into the helper nests the helper under itself, Julia's recursion
# limit ends those frames as limited, and a limited frame is not cached: a
# process that has to infer binding itself then repeats each analysis for
# every path that reaches it, and on Julia 1.12.7 did not finish its first
# lowering (snag `first-rkbrmi-low-59c952cd`; 43 analysis closure types in
# these instances before the helpers stopped specializing on `f`).
@testset "structural cache: no helper is specialized on an analysis" begin
    bind_data(_scache_lower(_scache_design(4)), _scache_design(4))
    @test _scache_analysis_types() == Set{Any}((Any,))
end

# `build_kernel` takes a bound plan, a finished binding, so it computes each
# structural analysis once and reuses the ones `bind_data` computed for that
# plan. Outside the cache every read of an analysis computes it again, and
# validation reads some of them once per name a definition mentions (snag
# fitted-open-on-a-3082f909).
@testset "structural cache: build_kernel reuses a binding's analyses" begin
    same(a, b) = _SCACHE._same_program(a, b)
    unbound = _scache_lower(_scache_design(4))
    bound = bind_data(unbound, _scache_design(6))
    # The program without the cache, as `kernel_expr` computes it by itself.
    reference = _SCACHE._program_identity(_scache_program(bound))
    @test same(build_kernel(bound).program, reference)
    builds = KernelBuildCache()
    @test same(build_kernel(bound; cache = builds).program, reference)
    @test same(build_kernel(bind_data(unbound, _scache_design(9)); cache = builds).program,
        reference)
    @test !_SCACHE._structural_enabled()
    _SCACHE._STRUCTURAL_CACHE_CHECK[] = true
    try
        # Every analysis a build reads from the cache equals its recomputation.
        @test same(build_kernel(bound).program, reference)
        @test same(build_kernel(bound; cache = builds).program, reference)
        # Positive control: the build reads the entries the binding stored.
        cache = _scache_entries(unbound)
        stale = [k for k in keys(cache) if k isa Tuple && first(k) isa Tuple &&
            first(first(k)) === :module_data_names]
        @test !isempty(stale)
        foreach(k -> cache[k] = Set([:not_a_definition]), stale)
        @test_throws ErrorException build_kernel(bound)
        empty!(cache)
        @test same(build_kernel(bound).program, reference)
    finally
        _SCACHE._STRUCTURAL_CACHE_CHECK[] = false
    end
    # A plan a build refuses is refused the same way.
    @test_throws ReactiveKernelsPPL.ContractValidationError build_kernel(unbound)
    # A build registers no cache: a plan no binding registered (here a copy)
    # keeps its analyses for the build only, so nothing of it outlives the build.
    # A lookup also drops the caches of lowerings collected since the last one
    # (`_structural_cache`), so the table may shrink meanwhile but never grows.
    table = _SCACHE._STRUCTURAL_CACHES
    registered() = lock(() -> sum(length, values(table.entries); init = 0), table.lock)
    registered(anchor) = lock(table.lock) do
        any(e -> e[1].value === anchor, get(table.entries, objectid(anchor), ()))
    end
    @test registered(bound.assignments)   # positive control: a binding registers
    # A build records that its binding generates its program, so the first
    # query of the build need not generate it again (`_check_built_program`).
    # The record holds because the check would generate the same program.
    own = build_kernel(bound)
    @test ReactiveKernelsPPL._checked_program(bound, own.program)
    @test same(ReactiveKernelsPPL._binding_program(bound, own.program), own.program)
    @test !ReactiveKernelsPPL._checked_program(bound, deepcopy(own.program))
    copied = deepcopy(bound)
    before = registered()
    @test same(build_kernel(copied).program, reference)
    @test same(build_kernel(copied; cache = builds).program, reference)
    @test !registered(copied.assignments)
    @test registered() <= before
end
