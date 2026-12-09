module FreshConstructorTests

using DifferentiationInterface, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test
const RK = ReactiveKernels
const PPL = ReactiveKernelsPPL

function fresh_plan(shift)
    mod = Module(gensym(:FreshHelpers))
    Core.eval(mod, :(using ReactiveKernels, ReactiveKernelsPPL))
    model = Core.eval(mod, quote
        @kernel local_mean(a::Float64) = begin
            shifted::Float64 = a + $shift
            return shifted
        end
        @rkppl begin
            a ~ Normal(0, 1)
            mu = local_mean(a)
            y ~ Normal(mu, 1)
        end
    end)
    (; mod, plan = model() | (; y = 0.0))
end

uses_module(x, mod) = x isa GlobalRef && x.mod === mod
uses_module(x::QuoteNode, mod) = uses_module(x.value, mod)
uses_module(x::Expr, mod) = any(a -> uses_module(a, mod), x.args)

@testset "fresh builds share instructions and use their own helper graphs" begin
    shifts = (1.0, 2.0, -0.5, 1.0)
    cases = fresh_plan.(shifts)
    first_build = build_kernel(first(cases).plan)
    cache = PPL._kernel_constructors
    probe = RK._KernelConstructors(cache.mod)
    def = kernel_expr(first(cases).plan, first_build.layout)
    RK._kernel_eval_definition(probe, def)
    key = only(keys(probe.thunks))
    thunk = cache.thunks[key]
    jobs = [Threads.@spawn build_kernel(c.plan) for c in Base.tail(cases)]
    builds = [first_build; fetch.(jobs)]
    @test cache.thunks[key] === thunk
    for c in Base.tail(cases)
        RK._kernel_eval_definition(probe, kernel_expr(c.plan, assign_layout(c.plan)))
    end
    @test length(probe.thunks) == 1
    @test all(i -> builds[i].spec.graph !== first_build.spec.graph, 2:length(builds))

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    samplers = [prepare_sampler(built, c.plan, [0.0]; backend) for (built, c) in zip(builds, cases)]
    for i in (4, 2, 3, 1)
        query, shift = samplers[i], shifts[i]
        source = code_expr(query.kernel)
        @test uses_module(source, cases[i].mod)
        @test !any(j -> j != i && uses_module(source, cases[j].mod), eachindex(cases))
        for u in (0.0, 0.7)
            v, g = sampler_value_and_gradient!(query, zeros(1), [u])
            @test v ≈ -log(2pi) - (u^2 + (u + shift)^2) / 2
            @test only(g) ≈ -2u - shift
        end
    end

    # Compare the ordinary evaluator on the very same emission and helper
    # namespace. Fresh temporary names and quoted scheduling identities may
    # differ in code_expr; the executable expression must still agree.
    c = last(cases)
    built = last(builds)
    def = kernel_expr(c.plan, built.layout)
    spec = RK._kernel_eval_definition(PPL.PPLGeneratedModels, def)
    control = merge(built, (; spec = PPL._register_packed_check!(spec, built.layout)))
    ordinary = prepare_query(control, c.plan, :sampler)
    cached = prepare_query(built, c.plan, :sampler)
    @test isequal(RK._program_expression(ordinary.f), RK._program_expression(cached.f))
end

struct TypeCell
    value::Union{DataType,Nothing}
end

function Base.getindex(cell::TypeCell)
    yield()
    cell.value === nothing && error("missing element type")
    cell.value
end

function typed_definition(value)
    annotation = Expr(:ref, QuoteNode(value))
    :(identity_kernel(x::$annotation) = begin
        y = identity(x)
        return y
    end)
end

@noinline function transient_build(cache)
    cell = Ref{Any}(Float64)
    RK._kernel_eval_definition(cache, typed_definition(cell))
    WeakRef(cell)
end

@testset "the constructor releases its build inputs, including on an error" begin
    cache = RK._KernelConstructors(PPL.PPLGeneratedModels)
    weak = transient_build(cache)
    GC.gc()
    @test weak.value === nothing
    thunk = only(values(cache.thunks))
    outer = Any[:outer]
    task_local_storage(RK._CONSTRUCTOR_INPUTS, outer) do
        @test_throws ErrorException RK._kernel_eval_definition(cache, typed_definition(TypeCell(nothing)))
        @test RK._constructor_inputs() === outer
        @test only(values(cache.thunks)) === thunk
    end
    types = (Float32, Int64, Float64)
    jobs = [Threads.@spawn RK._kernel_eval_definition(cache, typed_definition(TypeCell(T))) for T in types]
    for (T, job) in zip(types, jobs)
        @test fetch(job).ports[:x] isa Value{T}
    end
end

@testset "Julia lowers authored type expressions on every fresh build" begin
    cache = RK._KernelConstructors(PPL.PPLGeneratedModels)
    for (annotation, value) in ((:(Vector{T} where T <: AbstractFloat), [2.5]),
                                (:(typeof(2^-1)), 0.5),
                                (:(let; local_type(x) = x; local_type(Float64); end), 2.5))
        def = :(identity_kernel(x::$annotation) = begin
            y = identity(x)
            return y
        end)
        for _ in 1:2
            k = prepare(RK._kernel_eval_definition(cache, def))
            @test Base.invokelatest(k, value) == value
        end
    end
    @test isempty(cache.thunks)
end

vocabulary(x) = sort(unique(x))
const LEVEL_MODEL = quote
    classes = vocabulary(group_fit)
    coef[levels(classes)] .~ Normal.(0, 1)
    mu = coef[group]
    y .~ Normal.(mu, 1)
end

@noinline function build_levels(cache, groups; source=LEVEL_MODEL, check=true)
    train = (; group=groups, group_fit=groups, y=Float64.(groups))
    design = (; group=[2, 1], y=[2., 4.])
    lower(d; kwargs...) = lower_rkppl(source, d; mod=(@__MODULE__), conditioned=(:y,), kwargs...)
    fit = frozen_values(bind_data(lower(train), train), :classes)
    plan = bind_data(lower(design; frozen=fit), design)
    # bind_data's structural-analysis table sweeps dead lowering owners
    # periodically. Give construction a separate copy to measure what the
    # build handle itself can keep alive after the caller drops its plan.
    check || (plan = deepcopy(plan))
    cached = build_kernel(plan; cache)
    if check
        fresh = build_kernel(plan)
        u = zeros(cached.layout.total)
        @test cached.layout.total == length(unique(groups)) + (source !== LEVEL_MODEL)
        @test cached.program == fresh.program
        target = prepare_query(cached, plan, :sampler)
        @test Base.invokelatest(target, u) ≈ Base.invokelatest(prepare_query(fresh, plan, :sampler), u)
        @test_throws PPL.ContractValidationError Base.invokelatest(target, zeros(length(u)+1))
    end
    (; levels=WeakRef(plan.frozen.values.classes), design=WeakRef(plan.columns[:y]), graph=WeakRef(cached.spec.graph))
end

@testset "an explicit constructor uses each frozen layout and releases the fit" begin
    cache = KernelBuildCache()
    build_levels(cache, [1, 2, 1])
    first_entry = cache.entry
    @test first_entry !== nothing
    build_levels(cache, [1, 2, 3])
    # This particular program reads the fitted width from a graph input.
    @test cache.entry === first_entry
    extended = copy(LEVEL_MODEL)
    push!(extended.args, :(extra ~ Normal(0, 1)))
    build_levels(cache, [1, 2, 3]; source=extended)
    @test cache.entry !== first_entry
    @test any(a.run === b.run for a in first_entry.constructor.steps,
              b in cache.entry.constructor.steps)

    refs = build_levels(cache, [4, 2, 1]; check=false)
    GC.gc(true)
    @test refs.levels.value === nothing
    @test refs.design.value === nothing
    @test refs.graph.value === nothing
end

@testset "one constructor splices independent generated helper namespaces" begin
    cache = KernelBuildCache()
    cases = fresh_plan.((1., -2., 3.))
    first_build = build_kernel(cases[1].plan; cache)
    entry = cache.entry
    @test entry !== nothing
    others = fetch.([Threads.@spawn build_kernel(c.plan; cache) for c in cases[2:end]])
    @test cache.entry === entry
    builds = [first_build; others]
    for (built, c, shift) in zip(builds, cases, (1., -2., 3.))
        target = prepare_query(built, c.plan, :sampler)
        @test Base.invokelatest(target, [0.5]) ≈ -log(2pi) - (0.5^2 + (0.5+shift)^2)/2
    end
    old = kernel_revision(first_build.spec)
    value!(first_build.spec.graph, :additional, Float64)
    @test old != kernel_revision(first_build.spec)
    @test all(v -> v.name !== :additional, values(others[1].spec.graph.values))
end

@testset "generated native calls get the code of the current namespace" begin
    cache = KernelBuildCache()
    source = quote
        a ~ Normal(0, 1)
        mu = adjustment(a)
        y ~ Normal(mu, 1)
    end
    entry = nothing
    for shift in (1., 4.)
        mod = Module(gensym(:NativeFit))
        generated = RK.compile(:(x -> x + $shift))
        Core.eval(mod, :(const adjustment = $generated))
        data = (; y=0.)
        plan = bind_data(lower_rkppl(source, data; mod, conditioned=(:y,)), data)
        built = build_kernel(plan; cache)
        @test cache.entry !== nothing
        entry === nothing || @test cache.entry === entry
        entry = cache.entry
        target = prepare_query(built, plan, :sampler)
        @test Base.invokelatest(target, [0.5]) ≈ -log(2pi) - (0.5^2 + (0.5+shift)^2)/2
    end
end

# BRM emits a fitted `x_loc = constant(...)` as a helper of its emitted
# namespace applied to the fitted number, `x_loc = brm_value_function(45.9)`
# (snag rkppl-build-kern-3290708d). The number is part of the program: a
# repeat replays, another number stages its own instructions.
@testset "a native call over numbers stages and replays" begin
    cache = KernelBuildCache()
    source(loc) = quote
        a ~ Normal(0, 1)
        c = value_function($loc)
        d = scaled(a, 2.0, 2.0)
        y ~ Normal(c + d, 1)
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    entry = nothing
    for (loc, shift, replayed) in ((45.9, 1., false), (45.9, 4., true), (2.5, 1., false))
        mod = Module(gensym(:EmittedConstant))
        Core.eval(mod, :(value_function(x) = x + $shift))
        Core.eval(mod, :(scaled(x, y, z) = x * y - z))
        data = (; y=0.)
        plan = bind_data(lower_rkppl(source(loc), data; mod, conditioned=(:y,)), data)
        built = build_kernel(plan; cache)
        @test haskey(cache.entry, :definition)
        @test (cache.entry === entry) == replayed
        entry = cache.entry
        @test built.program == build_kernel(plan).program
        query = prepare_sampler(built, plan, [0.0]; backend)
        for u in (0.0, 0.7)
            mu = loc + shift + 2u - 2
            v, g = sampler_value_and_gradient!(query, zeros(1), [u])
            @test v ≈ -log(2pi) - (u^2 + mu^2) / 2
            @test only(g) ≈ -u - 2mu
        end
    end
end

@testset "a unit-interval parameter reuses its graph constructor" begin
    model = @rkppl begin
        p ~ Beta(2, 3)
        y ~ Bernoulli(p)
    end
    plan = model() | (; y=true)
    cache = KernelBuildCache()
    first = build_kernel(plan; cache)
    entry = cache.entry
    @test entry !== nothing
    second = build_kernel(plan; cache)
    @test cache.entry === entry
    @test second.spec.graph !== first.spec.graph
    staged = prepare_query(second, plan, :sampler)
    fresh = prepare_query(build_kernel(plan), plan, :sampler)
    for u in ([-1.0], [0.5])
        p = 1 / (1 + exp(-only(u)))
        density = Base.invokelatest(staged, u)
        @test density ≈ log(12) + 3log(p) + 3log1p(-p)
        @test density ≈ Base.invokelatest(fresh, u)
    end
end

function check_constructor(source, designs)
    cache = KernelBuildCache()
    for data in designs
        plan = bind_data(lower_rkppl(source, data; mod=@__MODULE__, conditioned=(:y,)), data)
        first = build_kernel(plan; cache)
        entry = cache.entry
        @test entry !== nothing
        second = build_kernel(plan; cache)
        @test cache.entry === entry
        @test first.spec.graph !== second.spec.graph
        reference = build_kernel(plan)
        queries = map(m -> prepare_query(m, plan, :sampler), (first, second, reference))
        for v in (-0.3, 0.4)
            u = fill(v, reference.layout.total)
            a, b, r = map(q -> Base.invokelatest(q, u), queries)
            @test a ≈ r
            @test b ≈ r
        end
    end
end

@testset "finite interval constructors use the current bound data" begin
    designs = ((; y=[0.2, -0.1, 0.3], lower=0.4, upper=2.0),
               (; y=[0.5, 1.2], lower=-1.5, upper=0.75))
    for prior in (:(Uniform(0, 1)), :(Uniform(0.3, 2)), :(Uniform(lower, upper)),
                  :(truncated(Normal(0, 1), lower, upper)))
        check_constructor(quote
            p ~ $prior
            y .~ Normal.(p, 1)
        end, designs)
    end
end

@testset "replaying a nested child releases the previous fitted inputs" begin
    cache = KernelBuildCache()
    source = copy(LEVEL_MODEL)
    push!(source.args, :(extra ~ truncated(Normal(0, 1), 0.2, 2.0)))
    build_levels(cache, [1, 2, 1]; source)
    entry = cache.entry
    @test entry !== nothing
    refs = build_levels(cache, [4, 2, 1]; source, check=false)
    @test cache.entry === entry
    GC.gc(true)
    @test refs.levels.value === nothing
    @test refs.design.value === nothing
    @test refs.graph.value === nothing
end

@testset "scaled correlated coefficients retain graph assembly" begin
    check_constructor(quote
        b[1:2, 1:2] .~ Normal.(0, 1)
        L ~ LKJCholesky(2, 2.0)
        s[1:2] .~ LogNormal.(0, 1)
        v = b * transpose(s .* L)
        mu = v[g, 1] .+ x .* v[g, 2]
        y .~ Normal.(mu, 1)
    end, ((; g=[1, 2, 1], x=[1., 0., 2.], y=[0., 1., 0.5]),))
end

@testset "a truncated prior stages its library normalizer kernel" begin
    # The normalizer is a library `@kernel` the expansion inlines. A hit
    # requires that same binding at the revision it was expanded from.
    source = quote
        a ~ truncated(Normal(0, 1), lower, upper)
        y ~ Normal(a, 1)
    end
    plan(data) = bind_data(lower_rkppl(source, data; mod=@__MODULE__, conditioned=(:y,)), data)
    designs = ((; y=0.3, lower=0.2, upper=2.0), (; y=-0.4, lower=-1.0, upper=0.5))
    cache = KernelBuildCache()
    entry = nothing
    for data in designs
        p = plan(data)
        built = build_kernel(p; cache)
        @test haskey(cache.entry, :definition)
        entry === nothing || @test cache.entry === entry
        entry = cache.entry
        staged, fresh = map(m -> prepare_query(m, p, :sampler), (built, build_kernel(p)))
        for u in (-0.5, 0.4)
            @test Base.invokelatest(staged, [u]) ≈ Base.invokelatest(fresh, [u])
        end
    end
    # The reported case: literal bounds.
    literal = bind_data(lower_rkppl(quote
        a ~ truncated(Normal(0, 1), 0.2, 2.0)
        y ~ Normal(a, 1)
    end, (; y=0.3); mod=@__MODULE__, conditioned=(:y,)), (; y=0.3))
    literal_cache = KernelBuildCache()
    build_kernel(literal; cache=literal_cache)
    @test haskey(literal_cache.entry, :definition)
    normalizer = PPL._ppl_log_tail_difference
    old = normalizer.ports[:mass]
    central = plan(first(designs))
    central_before = Base.invokelatest(
        prepare_query(build_kernel(central; cache), central, :sampler), [0.4])
    # Central Normal intervals use their direct mass calculation. Mutate the
    # log-tail helper where that branch actually runs, and retain the central
    # case to check that its inactive helper does not change the result.
    p = plan(merge(first(designs), (; lower=9.0, upper=10.0)))
    before = Base.invokelatest(prepare_query(build_kernel(p; cache), p, :sampler), [0.4])
    try
        normalizer.ports[:mass] = normalizer.ports[:a]
        edited = build_kernel(p; cache)
        @test cache.entry !== entry
        actual = Base.invokelatest(prepare_query(edited, p, :sampler), [0.4])
        @test actual ≈ Base.invokelatest(prepare_query(build_kernel(p), p, :sampler), [0.4])
        @test actual != before
        @test Base.invokelatest(
            prepare_query(build_kernel(central; cache), central, :sampler), [0.4]) ≈ central_before
    finally
        normalizer.ports[:mass] = old
    end
    restored = build_kernel(p; cache)
    @test Base.invokelatest(prepare_query(restored, p, :sampler), [0.4]) ≈ before
end

@testset "a data-bound LKJ shape keeps staged assembly" begin
    # The normalizing constant then calls the library's log-gamma rule.
    source = quote
        b[1:2, 1:2] .~ Normal.(0, 1)
        L ~ LKJCholesky(2, eta)
        s[1:2] .~ LogNormal.(0, 1)
        v = b * transpose(s .* L)
        mu = v[g, 1] .+ x .* v[g, 2]
        y .~ Normal.(mu, 1)
    end
    designs = ((; g=[1, 2, 1], x=[1., 0., 2.], y=[0., 1., 0.5], eta=2.0),
               (; g=[2, 1], x=[0.5, 1.], y=[1., 0.], eta=3.5))
    check_constructor(source, designs)
    cache = KernelBuildCache()
    entries = map(designs) do data
        plan = bind_data(lower_rkppl(source, data; mod=@__MODULE__, conditioned=(:y,)), data)
        build_kernel(plan; cache)
        @test haskey(cache.entry, :definition)
        cache.entry
    end
    @test allequal(entries)
end

@testset "monotonic effects retain nested numerical calls" begin
    check_constructor(quote
        w ~ Dirichlet(alpha)
        v = cumsum(vcat(0.0, w))
        mu = v[r]
        y .~ Normal.(mu, 1)
    end, ((; alpha=[2., 3.], r=[1, 3, 2], y=[0.2, 0.75, 0.6]),))
end

@testset "nested numerical calls use the current model's binding" begin
    cache = KernelBuildCache()
    source = quote
        a ~ Normal(0, 1)
        mu = 2 * adjust(a)
        y ~ Normal(mu, 1)
    end
    entries = []
    for f in (sin, sin, cos)
        mod = Module(gensym(:Numerics))
        Core.eval(mod, :(const adjust = $f))
        data = (; y=1.5)
        plan = bind_data(lower_rkppl(source, data; mod, conditioned=(:y,)), data)
        built = build_kernel(plan; cache)
        @test cache.entry !== nothing
        push!(entries, cache.entry)
        query = prepare_query(built, plan, :sampler)
        a = 0.3
        @test Base.invokelatest(query, [a]) ≈ -log(2pi) - (a^2 + (data.y - 2f(a))^2)/2
    end
    @test entries[1] === entries[2]
end

const PLATE_CHILD_MODEL = quote
    p ~ Uniform(lo, hi)
    vs = cumsum(vcat(p, p))
    @plate for i in eachindex(g)
        mu[i] = adjust(vs[g[i]])
    end
    y .~ Normal.(mu, 1)
end

# Each module defines its own child with the same boundary. `body` decides
# what the child computes, so a replay must read the current definition.
function plate_child_module(body)
    mod = Module(gensym(:PlateChild))
    Core.eval(mod, :(using ReactiveKernels))
    Core.eval(mod, :(@kernel adjust(x::Float64) = $body))
    mod
end

plate_child_plan(mod, data) =
    bind_data(lower_rkppl(PLATE_CHILD_MODEL, data; mod, conditioned=(:y,)), data)

# A staged template names an imported function by its defining module.
# Expansion names e.g. a plate's argument ports with gensyms, also inside the
# generated plate functions. Two expansions of one program then print alike.
canonical_refs(x) = x isa GlobalRef && isdefined(x.mod, x.name) ?
    GlobalRef(Base.binding_module(x.mod, x.name), x.name) :
    x isa Expr ? Expr(x.head, Any[canonical_refs(a) for a in x.args]...) : x
canonical_code(x) = replace(string(Base.remove_linenums!(canonical_refs(x))), r"#\d+" => "#")

function check_plate_child(built, plan)
    reference = build_kernel(plan)
    @test built.program == reference.program
    @test built.spec.graph !== reference.spec.graph
    port_names(m) = sort(String.(filter(n -> !startswith(String(n), "##"), collect(keys(m.spec.ports)))))
    @test port_names(built) == port_names(reference)
    @test count(n -> startswith(String(n), "##"), keys(built.spec.ports)) ==
        count(n -> startswith(String(n), "##"), keys(reference.spec.ports))
    staged, ordinary = map(m -> prepare_query(m, plan, :sampler), (built, reference))
    @test canonical_code(code_expr(staged)) == canonical_code(code_expr(ordinary))
    for u in (-0.4, 0.3)
        @test Base.invokelatest(staged, [u]) ≈ Base.invokelatest(ordinary, [u])
    end
    Base.invokelatest(staged, [0.3])
end

@noinline function released_plate_child(cache, mod)
    y = [1.5, 2.5, 0.5, 3.0]
    plan = plate_child_plan(mod, (; lo=0.5, hi=4.0, g=[2, 2, 1, 2], y))
    built = build_kernel(plan; cache)
    (; design=WeakRef(plan.columns[:y]), graph=WeakRef(built.spec.graph))
end

@testset "a nested child in a plate replays without expanding the program" begin
    data = (; lo=0., hi=2., g=[1, 2], y=[.2, .8])
    double = plate_child_module(quote
        z::Float64 = 2 * x
        return z
    end)
    cache = KernelBuildCache()
    plan = plate_child_plan(double, data)
    first_build = build_kernel(plan; cache)
    entry = cache.entry
    # The staged entry expands the program once with a boundary for the
    # child. A current-operands entry (`form`) would expand it on every build.
    @test entry !== nothing && haskey(entry, :definition)
    second = build_kernel(plan; cache)
    @test cache.entry === entry
    @test second.spec.graph !== first_build.spec.graph
    @test second.spec.ports !== first_build.spec.ports
    doubled = check_plate_child(second, plan)

    # Another child with the same boundary, including one with an internal
    # value, still provides its own graph to the saved assembly.
    triple = plate_child_module(quote
        w::Float64 = x + x
        z::Float64 = w + x
        return z
    end)
    @test check_plate_child(build_kernel(plate_child_plan(triple, data); cache), plate_child_plan(triple, data)) != doubled
    @test cache.entry === entry

    # Late-bound data with another row count and bounds.
    other = (; lo=-1., hi=3., g=[2, 1, 2], y=[.5, -.2, 1.1])
    check_plate_child(build_kernel(plate_child_plan(double, other); cache), plate_child_plan(double, other))
    @test cache.entry === entry

    plans = [plate_child_plan(m, data) for m in (double, triple, double)]
    builds = fetch.([Threads.@spawn build_kernel(p; cache) for p in plans])
    @test cache.entry === entry
    @test allunique([b.spec.graph for b in builds])
    for (built, p) in zip(builds, plans)
        check_plate_child(built, p)
    end
    value!(builds[1].spec.graph, :additional, Float64)
    @test all(b -> all(v -> v.name !== :additional, values(b.spec.graph.values)), builds[2:end])

    refs = released_plate_child(cache, double)
    @test cache.entry === entry
    GC.gc(true)
    @test refs.design.value === nothing
    @test refs.graph.value === nothing

    # A child with a computed argument outside a plate is lifted into its
    # own port, named for the call.
    lifted = KernelBuildCache()
    source = quote
        a ~ Normal(0, 1)
        mu = 2 * adjust(a + 1)
        y ~ Normal(mu, 1)
    end
    for m in (double, triple)
        p = bind_data(lower_rkppl(source, (; y=1.5); mod=m, conditioned=(:y,)), (; y=1.5))
        check_plate_child(build_kernel(p; cache=lifted), p)
        @test haskey(lifted.entry, :definition)
    end
end

authored_plates(built) = [r.op for r in built.spec.graph.recipes if r.op isa RK._AuthoredPlateOp]

@testset "a replay reuses a plate cell's preparation while its child is current" begin
    data = (; lo=0., hi=2., g=[1, 2], y=[.2, .8])
    mod = plate_child_module(quote
        z::Float64 = 2 * x
        return z
    end)
    cache = KernelBuildCache()
    first_build = build_kernel(plate_child_plan(mod, data); cache)
    # The program's other plates are cells too; this one reads the child.
    child_memo(entry) = only(filter(m -> !isempty(m.operands), entry.constructor.memos))
    memo = child_memo(cache.entry)
    kept = memo.value
    @test kept isa RK._AuthoredPlateOp
    # A hit gives each build its own copy of the kept cell.
    plan = plate_child_plan(mod, data)
    second = build_kernel(plan; cache)
    @test memo.value === kept
    cell(built) = only(filter(op -> typeof(op) === typeof(kept), authored_plates(built)))
    op = cell(second)
    @test op !== kept && op !== cell(first_build)
    @test op.kernel.plan.graph !== kept.kernel.plan.graph
    doubled = check_plate_child(second, plan)
    # An edit of one build's cell graph stays in that build.
    third = build_kernel(plan; cache)
    value!(op.kernel.plan.graph, :local_edit, Float64)
    edited(x) = any(v -> v.name === :local_edit, values(x.kernel.plan.graph.values))
    @test edited(op) && !edited(memo.value) && !edited(cell(third))

    # Another child with the same boundary bound to the same name, then an
    # edit of its graph: each makes the next replay prepare the cell from the
    # current child. The program, and so the entry, stays the same.
    body = quote
        z::Float64 = x + 5
        return z
    end
    Core.eval(mod, :(@kernel adjust(x::Float64) = $body))
    plan = plate_child_plan(mod, data)
    rebound = check_plate_child(build_kernel(plan; cache), plan)
    @test child_memo(cache.entry) === memo
    @test rebound != doubled
    @test memo.value !== kept
    after_rebind = memo.value
    # A graph edit that keeps the child's boundary and result is another
    # revision of it: the next replay prepares the cell again.
    child = Base.invokelatest(getglobal, mod, :adjust)
    value!(child.graph, :unused_extra, Float64)
    @test check_plate_child(build_kernel(plan; cache), plan) == rebound
    @test memo.value !== after_rebind
    @test child_memo(cache.entry) === memo
end

@testset "a child in a lazy branch expands only its current operands" begin
    mod = plate_child_module(quote
        z::Float64 = x + 1
        return z
    end)
    data = (; y=1.5)
    plan = bind_data(lower_rkppl(quote
        a ~ Normal(0, 1)
        mu = a > 0 ? adjust(a) : 2a
        y ~ Normal(mu, 1)
    end, data; mod, conditioned=(:y,)), data)
    cache = KernelBuildCache()
    build_kernel(plan; cache)
    entry = cache.entry
    # The staged expansion refuses this call once. Later builds of the same
    # program go straight to the reusable current-operands assembly.
    @test entry !== nothing && haskey(entry, :form) && entry.unstaged !== nothing
    builds = [build_kernel(plan; cache) for _ in 1:2]
    @test cache.entry === entry
    reference = prepare_query(build_kernel(plan), plan, :sampler)
    for built in builds, a in (-0.4, 0.4)
        @test Base.invokelatest(prepare_query(built, plan, :sampler), [a]) ≈
            Base.invokelatest(reference, [a]) ≈
            -log(2pi) - (a^2 + (data.y - (a > 0 ? a + 1 : 2a))^2)/2
    end
end

@testset "a fitted closure keeps its ordinary build behavior" begin
    cache = KernelBuildCache()
    mod = Module(gensym(:FittedCapture))
    bias = [1.]
    f = let bias=bias
        x -> x + only(bias)
    end
    @test !PPL._build_type(Vector{T} where T<:typeof(f))
    @test PPL._build_type(Union{Nothing,Vector{T}} where T)
    Core.eval(mod, :(const adjustment = $f))
    source = quote
        a ~ Normal(0, 1)
        mu = adjustment(a)
        y ~ Normal(mu, 1)
    end
    data = (; y=0.)
    for shift in (1., 3.)
        bias[1] = shift
        plan = bind_data(lower_rkppl(source, data; mod, conditioned=(:y,)), data)
        built = build_kernel(plan; cache)
        @test cache.entry === nothing
        @test Base.invokelatest(prepare_query(built, plan, :sampler), [0.]) ≈
            -log(2pi) - shift^2/2
    end
end

# Calls whose arguments the assembly instructions evaluate in Julia's order.
module AssemblyOrder
using ReactiveKernels
const LOG = Any[]
note(x...) = (push!(LOG, x); x)
pair(a, b) = (a, b)
mutable struct Box
    v::Any
end
keyword(a; k=1) = (push!(LOG, (:keyword, a, k)); a + k)
mutable_value = 10
reassign(v) = (global mutable_value = v; v)
empty_spec() = KernelSpec(Graph(), Dict{Symbol,Value}(), Symbol[], Symbol[], Symbol[])
end

@testset "staged assembly instructions keep Julia's evaluation order" begin
    A = RK._CONSTRUCTOR_ARGUMENT
    op(i) = Expr(:call, GlobalRef(Base, :getindex), A, i)
    G(n) = GlobalRef(AssemblyOrder, n)
    note(x...) = Expr(:call, G(:note), x...)
    pair(a, b) = Expr(:call, G(:pair), a, b)
    done(value) = Expr(:block, note(QuoteNode(:result), value), Expr(:call, G(:empty_spec)))
    programs = Any[
        # A recipe group and a nested graph inside a call's argument.
        Expr(:let, Expr(:block), Expr(:block,
            :(g = $(G(:Box))($(op(1)))),
            :(d = Base.Dict{Core.Symbol,Core.Any}()),
            :(d[$(op(2))] = $(note(QuoteNode(:declare), :(g.v), :(($(op(3)), $(op(4))))))),
            Expr(:block, note(QuoteNode(:group), :([$(op(5)), d[$(op(2))]])),
                 :(h = $(Expr(:let, Expr(:block), Expr(:block,
                     :(inner = $(pair(note(QuoteNode(:a)), note(QuoteNode(:b))))),
                     pair(:inner, :(Core.Tuple{Core.Int,Core.Float64}))))))),
            done(pair(:(g.v), pair(:h, :d))))),
        # A read before a later argument reassigns it; an assignment's value.
        Expr(:let, Expr(:block), Expr(:block,
            :(x = $(op(1))),
            :(y = $(pair(:x, Expr(:block, :(x = $(note(QuoteNode(:reassign)))))))),
            :(z = $(pair(Expr(:block, :(x = 5)), Expr(:block, :(x = 6))))),
            done(pair(:y, :((z, x)))))),
        # `a[i] = v`, `end`, keywords, splatting and branches.
        Expr(:let, Expr(:block), Expr(:block,
            :(v = Base.vect($(op(1)), $(op(2)), $(op(3)))),
            :(v[$(note(QuoteNode(:index), 2))[2]] = $(note(QuoteNode(:value)))),
            :(w = v[end]),
            Expr(:(=), :k, Expr(:call, G(:keyword),
                Expr(:parameters, Expr(:kw, :k, :($(note(QuoteNode(:kw)))[1] === :kw ? 3 : 4))),
                :($(note(QuoteNode(:positional)))[1] isa Symbol ? 1 : 2))),
            Expr(:(=), :kk, Expr(:call, G(:keyword), Expr(:parameters, :k), 1)),
            :(s = $(pair(:(Base.vect(v...)), :kk))),
            Expr(:(=), :b, Expr(:if, op(4), note(QuoteNode(:then)), note(QuoteNode(:else)))),
            Expr(:(=), :c, Expr(:&&, op(4), note(QuoteNode(:and)))),
            done(pair(:((w, k, s)), :((b, c)))))),
        # A global that a later argument changes.
        Expr(:let, Expr(:block), Expr(:block,
            :(a = $(pair(G(:mutable_value), Expr(:call, G(:reassign), 20)))),
            done(pair(:a, G(:mutable_value))))),
    ]
    operands = Any[:sym, :key, 1.5, true, :five]
    for form in programs
        logs = map((:julia, :instructions)) do how
            Core.eval(AssemblyOrder, :(mutable_value = 10))
            empty!(AssemblyOrder.LOG)
            spec = if how === :julia
                Core.eval(AssemblyOrder, Expr(:let, Expr(:(=), A, operands), form))
            else
                steps, n = RK._build_steps(AssemblyOrder, form)
                RK._run_build_steps(steps, n, operands)
            end
            @test spec isa KernelSpec
            repr(AssemblyOrder.LOG)
        end
        @test logs[1] == logs[2]
    end
end

# A recipe group, or a plate cell's graph, used to compile as one method per
# model: up to 92k LLVM instructions for one step of Bruno's joint PK/QT build
# (snag a-new-model-s-rk-0f45951b). Each instruction now holds one assembly
# call over positional reads, so another model reuses its compiled method.
@testset "staged assembly shares one-call instructions across models" begin
    calls(x) = x isa Expr ? (x.head === :call) + sum(calls, x.args; init=0) : 0
    function staged(source, data)
        cache = KernelBuildCache()
        plan = bind_data(lower_rkppl(source, data; mod=@__MODULE__, conditioned=(:y,)), data)
        build_kernel(plan; cache)
        @test cache.entry !== nothing && haskey(cache.entry, :constructor)
        cache.entry.constructor.steps
    end
    data = (; K=3, g=[1, 2, 3, 1], x=[.1, .2, .3, .4], y=[1., 2., 3., 4.])
    first_model = staged(quote
        mu0 ~ Normal(0, 1)
        tau ~ LogNormal(0, 1)
        sigma ~ LogNormal(0, 1)
        b ~ Normal(0, 1)
        z[1:K] .~ Normal.(0, 1)
        eta = mu0 .+ b .* x .+ tau .* z[g]
        y .~ Normal.(eta, sigma)
    end, data)
    second_model = staged(quote
        a0 ~ Normal(0, 2)
        a1 ~ Normal(0, 2)
        tau ~ LogNormal(0, 1)
        sigma ~ LogNormal(0, 1)
        z[1:K] .~ Normal.(0, 1)
        w[1:K] .~ Normal.(0, 1)
        eta = a0 .+ a1 .* x .+ tau .* z[g] .+ w[g] .* x
        y .~ Normal.(eta, sigma)
    end, data)
    for step in [first_model; second_model]
        @test calls(RK.RuntimeGeneratedFunctions.get_expression(step.run)) <= 1
    end
    compiled = Set(objectid(step.run) for step in first_model)
    reused = count(step -> objectid(step.run) in compiled, second_model)
    @test reused >= 0.9 * length(second_model)
end

end
