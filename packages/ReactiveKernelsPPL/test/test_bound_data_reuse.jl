module BoundDataReuseTests
using ReactiveKernels, ReactiveKernelsPPL, Serialization, Test

const calls = Ref(0)
function support(x)
    calls[] += 1
    (n = length(x), shift = sum(x))
end
prediction(x, a, s) = sum(a) .* x .+ s.shift

@testset "data definitions are shared by one binding" begin
    for sized in (false, true)
        declaration = sized ? :(a[1:s.n] .~ Normal.(0, 1)) : :(a ~ Normal(0, 1))
        source = quote
            s = support(x_fit)
            $declaration
            mu = prediction(x, a, s)
            y .~ Normal.(mu, 1)
        end
        data = (x = [0.5, 1.0, 1.5], x_fit = [0.2, 0.4], y = [0.1, 0.3, 0.5])
        plan = lower_rkppl(source, keys(data); conditioned = (:y,), mod = @__MODULE__)
        calls[] = 0
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        u = zeros(built.layout.total)
        prior = prepare_query(built, bound, :prior)
        @test calls[] == Int(sized)
        results = Dict{Symbol,Any}()
        for preset in (:sampler, :likelihood, :pointwise, :observations, :sampler)
            q = prepare_query(built, bound, preset)
            results[preset] = Base.invokelatest(q, u)
            @test calls[] == 1
        end
        results[:prior] = Base.invokelatest(prior, u)
        state = frozen_values(bound, :s)
        @test calls[] == 1
        frozen = bind_data(plan, data; frozen = state)
        @test build_kernel(frozen).program == built.program
        for preset in keys(results)
            q = prepare_query(built, frozen, preset)
            @test isequal(Base.invokelatest(q, u), results[preset])
        end
        @test calls[] == 1

        # Both rebinding the original structure and rebinding a binding get
        # new storage, even when the new values have the same shape.
        for base in (plan, bound)
            rebound = bind_data(base, merge(data, (; x_fit = [2.0, 4.0])))
            q = prepare_query(built, rebound, :observations)
            @test Base.invokelatest(q, u).y.location == fill(6.0, 3)
        end
        @test calls[] == 3
        old = prepare_query(built, bound, :observations)
        @test Base.invokelatest(old, u) == results[:observations]
        @test calls[] == 3
    end
end

const guarded_calls = Ref(0)
function guarded_support(x)
    guarded_calls[] += 1
    x < 0 && error("negative support")
    x + 1
end

@testset "cache follows demand and retains lazy branches" begin
    spec = @kernel begin
        x::Float64
        t::Float64
        unused = guarded_support(-1.0)
        shared = guarded_support(x)
        y = t + shared
        z = t * shared
        lazy = t > 0 ? guarded_support(-1.0) : x
    end
    cache = ReactiveKernels._DataValues(spec.graph)
    guarded_calls[] = 0
    for (want, expected) in ((:y, 5.0), (:z, 6.0), (:y, 5.0))
        q = prepare(spec; have = (:x, :t), want, bound = (; x = 2.0), _data_cache = cache)
        @test Base.invokelatest(q, 2.0) == expected
        @test guarded_calls[] == 1
    end
    q = prepare(spec; have = (:x, :t), want = :lazy, bound = (; x = 2.0),
        _data_cache = cache)
    @test guarded_calls[] == 1
    @test Base.invokelatest(q, -1.0) == 2.0
    @test guarded_calls[] == 1
    @test_throws "negative support" Base.invokelatest(q, 1.0)
    # A reused internal store must also notice a changed bound input.
    q = prepare(spec; have = (:x, :t), want = :y, bound = (; x = 4.0), _data_cache = cache)
    @test Base.invokelatest(q, 2.0) == 7.0
end

@testset "data subexpressions share across query cuts" begin
    spec = @kernel begin
        x::Float64
        t::Float64
        y = t + guarded_support(x)
        z = y * t
    end
    cache = ReactiveKernels._DataValues(spec.graph)
    guarded_calls[] = 0
    q = prepare(spec; have = (:x, :t), want = :y, bound = (; x = 2.0), _data_cache = cache)
    @test Base.invokelatest(q, 2.0) == 5.0
    r = prepare(spec; have = (:x, :t), want = :z, bound = (; x = 2.0), _data_cache = cache)
    @test Base.invokelatest(r, 2.0) == 10.0
    @test guarded_calls[] == 1
end

@testset "composed SMC queries share binding data" begin
    for inline in (false, true)
        rhs = inline ? :(a .* x .+ support(x_fit).shift) : :(a .* x .+ s.shift)
        source = quote
            s = support(x_fit)
            a ~ Normal(0, 1)
            mu = $rhs
            y .~ Normal.(mu, 1)
        end
        data = (x = [0.5, 1.0, 1.5], x_fit = [0.2, 0.4], y = [0.1, 0.3, 0.5])
        calls[] = 0
        bound = bind_data(lower_rkppl(source, keys(data);
            conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(bound)
        u = zeros(built.layout.total)
        sampler = Base.invokelatest(prepare_query(built, bound, :sampler), u)
        likelihood = Base.invokelatest(prepare_query(built, bound, :likelihood), u)
        for fresh in (Int[], collect(eachindex(u)))
            terms = ReactiveKernelsPPL._smc_window_terms(built, bound, fresh, u)
            kernel = ReactiveKernelsPPL._smc_selected_kernel(terms, collect(eachindex(u)), u)
            @test calls[] == 1
            @test Base.invokelatest(kernel, u) ≈ (isempty(fresh) ? likelihood : sampler)
        end
    end
end

@traceable function checked_shift(x)
    x > 0 || throw(ArgumentError("positive support required"))
    (shift = x + 1,)
end
checked_location(a, s) = fill(a + s.shift, 2)

@testset "ignored errors do not populate the ordinary binding cache" begin
    source = quote
        s = checked_shift(x_fit)
        a ~ Normal(0, 1)
        mu = checked_location(a, s)
        y .~ Normal.(mu, 1)
    end
    data = (x_fit = -2.0, y = [0.0, 0.0])
    bound = bind_data(lower_rkppl(source, keys(data);
        conditioned = (:y,), mod = @__MODULE__), data)
    spec = @kernel begin
        x_fit::Float64
        a::Float64
        s = checked_shift(x_fit)
        result = a + s.shift
    end
    q = ReactiveKernelsPPL._prepare_cached(bound, spec; have = (:x_fit, :a),
        want = :result, bound = (; x_fit = -2.0), on_error = :ignore)
    @test Base.invokelatest(q, 0.0) == -1.0
    @test_throws "positive support required" ReactiveKernelsPPL._prepare_cached(bound, spec;
        have = (:x_fit, :a), want = :result, bound = (; x_fit = -2.0))
end

@noinline function catalogue_query(built, bound, u)
    catalogue = density_factors(built, bound)
    selected = select_factors(catalogue; kind = :prior, site = :r, entries = 1)
    prepare_query(built, bound, selected; u0 = u)
end

@noinline function discarded_catalogues(built, bound, u, count)
    before = Set(objectid(g) for g in keys(bound.data_values.graphs))
    refs = WeakRef[]
    for _ in 1:count
        q = catalogue_query(built, bound, u)
        @test isfinite(q(u))
        for g in keys(bound.data_values.graphs)
            objectid(g) in before && continue
            push!(refs, WeakRef(g))
            push!(before, objectid(g))
        end
    end
    refs
end

# A recipe's source holds `GlobalRef`s, and `summarysize` follows each into its
# `Core.Binding`. From Julia 1.12 a binding also lists the code that uses it
# (`backedges`), so the walk would go on into code compiled anywhere in the
# process: hundreds of MB that grow with every compilation (snag
# rkppl-three-test-a6c9f114). Global bindings are not the binding's storage, so
# the walk stops there; Base's default exclusions stay.
const BINDING_STORAGE_EXCLUDE = Union{DataType, Core.TypeName, Core.MethodInstance, Core.Binding}

function collected_binding_size(bound)
    GC.gc(true)
    GC.gc(true)
    (; graphs = length(bound.data_values.graphs),
        bytes = Base.summarysize(bound.data_values; exclude = BINDING_STORAGE_EXCLUDE))
end

@noinline function discarded_binding_cache(graph)
    owner = ReactiveKernelsPPL._BindingData()
    policies = ReactiveKernels._graph_binding_cache(Dict{Any,Any}, graph, owner.cache_owner)
    cache = ReactiveKernels._DataValues(graph)
    value = ones(128)
    cache.values[:temporary] = value
    policies[nothing] = cache
    owner.graphs[graph] = WeakRef(policies)
    WeakRef(owner), WeakRef(value)
end

@testset "a retained graph releases a discarded binding's cached values" begin
    graph = Graph()
    owner, value = discarded_binding_cache(graph)
    GC.@preserve graph begin
        GC.gc(true)
        GC.gc(true)
    end
    @test owner.value === nothing
    @test value.value === nothing
    # The dead owner's payload is released even before another cache lookup.
    @test all(isnothing(entry[2][]) for entries in values(graph.preparations.bindings.entries)
        for entry in entries)
end

@noinline function discarded_graph_payloads(owner, count)
    for _ in 1:count
        graph = Graph()
        cache = ReactiveKernels._graph_binding_cache(Dict{Any,Any}, graph, owner.cache_owner)
        cache[:graph] = graph
        cache[:payload] = ones(100_000)
    end
    nothing
end

function collected_heap_bytes()
    GC.gc(true)
    GC.gc(true)
    Base.gc_live_bytes()
end

@testset "binding finalizers do not retain discarded graph payloads" begin
    # A WeakKeyDict keyed by the live binding appears to release weak graph
    # references, but its finalizers keep the payloads allocated. Measure the
    # live heap too: twenty retained payloads would add sixteen megabytes.
    owner = ReactiveKernelsPPL._BindingData()
    GC.@preserve owner begin
        discarded_graph_payloads(owner, 2)
        before = collected_heap_bytes()
        discarded_graph_payloads(owner, 20)
        after = collected_heap_bytes()
        @test after - before < 1_000_000
        println("graph payload live heap: before=", before, " after20=", after,
            " delta=", after - before)
    end
end

@noinline function discarded_graph_metadata(owner, count)
    for _ in 1:count
        ReactiveKernels._graph_binding_cache(Dict{Any,Any}, Graph(), owner.cache_owner)
    end
    nothing
end

@testset "a live binding does not accumulate finalizers for discarded graphs" begin
    owner = ReactiveKernelsPPL._BindingData()
    GC.@preserve owner begin
        discarded_graph_metadata(owner, 10)
        collected_heap_bytes()
        discarded_graph_metadata(owner, 1_000)
        before = collected_heap_bytes()
        sizes = Int[]
        for _ in 1:8
            discarded_graph_metadata(owner, 1_000)
            push!(sizes, collected_heap_bytes())
        end
        # Amortized cleanup may retain weak metadata between sweeps, but it
        # stays bounded. A callback per graph adds another 512 KiB here.
        @test maximum(sizes) - before < 256_000
        graph = Graph()
        cache = ReactiveKernels._graph_binding_cache(Dict{Any,Any}, graph, owner.cache_owner)
        registrations = length(owner.cache_owner.entries)
        @test ReactiveKernels._graph_binding_cache(Dict{Any,Any}, graph, owner.cache_owner) === cache
        @test length(owner.cache_owner.entries) == registrations
        @test count(entry -> entry.value !== nothing, owner.cache_owner.entries) == 1
        println("graph cleanup live heap: warm1000=", before, " batches=", sizes,
            " maximum_delta=", maximum(sizes) - before)
    end
end

@noinline function discarded_binding_metadata(graph, count)
    for _ in 1:count
        owner = ReactiveKernelsPPL._BindingData()
        ReactiveKernels._graph_binding_cache(Dict{Any,Any}, graph, owner.cache_owner)
    end
    nothing
end

@testset "a retained graph does not accumulate discarded binding metadata" begin
    graph = Graph()
    GC.@preserve graph begin
        discarded_binding_metadata(graph, 1_000)
        before = collected_heap_bytes()
        sizes = Int[]
        for _ in 1:8
            discarded_binding_metadata(graph, 1_000)
            push!(sizes, collected_heap_bytes())
        end
        @test maximum(sizes) - before < 256_000
        println("binding cleanup live heap: warm1000=", before, " batches=", sizes,
            " maximum_delta=", maximum(sizes) - before)
    end
end

@testset "copied graphs rebuild binding cache identities" begin
    graph = Graph()
    owner = ReactiveKernelsPPL._BindingData()
    owner.values[:authored] = [1.0, 2.0]
    original = ReactiveKernels._graph_binding_cache(Dict{Any,Any}, graph, owner.cache_owner)
    original[:temporary] = [3.0, 4.0]
    io = IOBuffer()
    serialize(io, (graph, owner))
    seekstart(io)
    for (copy_graph, copy_owner) in (deepcopy((graph, owner)), deserialize(io))
        cache = ReactiveKernels._graph_binding_cache(Dict{Any,Any}, copy_graph, copy_owner.cache_owner)
        @test isempty(cache)
        @test length(copy_graph.preparations.bindings.entries) == 1
        @test ReactiveKernels._graph_binding_cache(Dict{Any,Any}, copy_graph, copy_owner.cache_owner) === cache
        @test copy_owner.values[:authored] == owner.values[:authored]
        @test copy_owner.values[:authored] !== owner.values[:authored]
    end
    @test original[:temporary] == [3.0, 4.0]
end

@testset "discarded catalogues release graphs while live queries retain their values" begin
    model = @rkppl begin
        s = support(x_fit)
        sd_r ~ Exponential(1.0)
        r[1:J] .~ Normal.(s.shift, sd_r)
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(y)
            y[i] ~ Normal(r[g[i]] * x[i], sigma)
        end
    end
    J = 4
    n = 2J
    calls[] = 0
    bound = model(; J, x_fit = [0.2, 0.4], x = sin.(1:n),
        g = repeat(1:J; inner = 2)) | (; y = 0.3 .* cos.(1:n))
    built = build_kernel(bound)
    u = 0.1 .* sin.(1:built.layout.total)
    live = catalogue_query(built, bound, u)
    names = coordinate_names(built.layout)
    sd, r1 = only(findall(==(:sd_r), names)), only(findall(==(Symbol("r.1")), names))
    oracle(point) = -0.5log(2pi) - point[sd] - (point[r1] - 0.6)^2 / (2exp(2point[sd]))
    @test live(u) ≈ oracle(u)
    @test calls[] == 1
    shared = bound.data_values.values[:s]
    warm = collected_binding_size(bound)
    refs = discarded_catalogues(built, bound, u, 4)
    first_batch = collected_binding_size(bound)
    @test all(ref -> ref.value === nothing, refs)
    more = discarded_catalogues(built, bound, u, 12)
    second_batch = collected_binding_size(bound)
    @test all(ref -> ref.value === nothing, more)
    @test first_batch.graphs <= warm.graphs
    @test second_batch.graphs <= warm.graphs
    # Allow dictionary capacity bookkeeping, not another retained graph.
    @test second_batch.bytes <= first_batch.bytes + 4096
    @test calls[] == 1
    @test bound.data_values.values[:s] === shared
    for point in (u, u .+ 0.2)
        @test live(point) ≈ oracle(point)
    end
    println("catalogue retention: warm=", warm, " discarded4=", first_batch,
        " discarded16=", second_batch, " collected_graphs=", length(refs) + length(more))
end
end
