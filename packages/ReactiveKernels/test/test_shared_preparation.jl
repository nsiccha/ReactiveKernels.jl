using ReactiveKernels, Test

module SharedPreparationFixture
using ReactiveKernels
const calls = zeros(Int, 3)
basis(data) = (calls[1] += 1; data .^ 2)
weights(q, scale) = (calls[2] += 1; q .* scale)
normalizer(w, b) = (calls[3] += 1; sum(w) + sum(b))

@kernel explicit(samples, data, q, scale) = begin
    b = basis(data)
    w = weights(q, scale)
    offset = normalizer(w, b)
    values = plate(samples) do x
        x * sum(w) - offset
    end
    return values
end

function opaque(samples, data, q, scale)
    out = similar(samples)
    for i in eachindex(samples)
        b = basis(data)
        w = weights(q, scale)
        out[i] = samples[i] * sum(w) - normalizer(w, b)
    end
    return out
end
end

@testset "explicit shared dependencies and bound preparation" begin
    C = SharedPreparationFixture
    data, q, scale = [2., 3.], [.5, -.2], 1.7
    original_data, original_q = copy(data), copy(q)
    for n in (3, 30)
        samples = collect(1.:n)
        fill!(C.calls, 0)
        reference = C.opaque(samples, data, q, scale)
        @test C.calls == [n, n, n]
        fill!(C.calls, 0)
        live = prepare(C.explicit; bound=(; data))
        @test C.calls == [1, 0, 0]
        @test live(samples, q, scale) == reference
        @test C.calls == [1, 1, 1]
        @test live(samples, 2q, scale) == C.opaque(samples, data, 2q, scale)
        fill!(C.calls, 0)
        @test live(samples, q, 2scale) == C.opaque(samples, data, q, 2scale)
        @test C.calls == [n, n+1, n+1]

        fill!(C.calls, 0)
        fixed = prepare(C.explicit; bound=(; data, q, scale))
        @test C.calls == [1, 1, 1]
        @test fixed(samples) == reference
        @test fixed(samples .+ 1) == (samples .+ 1) .* sum(q .* scale) .-
            (sum(q .* scale) + sum(data .^ 2))
        @test C.calls == [1, 1, 1]
        fill!(C.calls, 0)
        rebound = prepare(C.explicit; bound=(; data=2data, q, scale))
        @test C.calls == [1, 1, 1]
        @test rebound(samples) == samples .* sum(q .* scale) .-
            (sum(q .* scale) + sum((2data) .^ 2))

        fill!(C.calls, 0)
        weights_only = prepare(C.explicit; want=:w, bound=(; data))
        @test C.calls == [0, 0, 0]
        @test weights_only(samples, q, scale) == q .* scale
        @test C.calls == [0, 1, 0]
    end
    @test data == original_data && q == original_q
end

# A prepared child spliced into the outer graph, the shape of the ShinyRK
# simulation graph (three prepared children behind a bound schedule).
module CachedBoundFixture
using ReactiveKernels
const calls = Ref(0)
basis(data) = (calls[] += 1; data .^ 2)
const child = prepare(@kernel scaled_child(w, q) = begin
    r = w .* q
    return r
end)
@kernel nested(data, q) = begin
    b = basis(data)
    r = child(b, q)
    total = sum(r)
    return total
end
# A plate cell whose lazy branch reads a bound plate argument: the partial
# evaluator splits the plate per binding, so its residual is value-dependent.
@kernel masked(x, mask) = begin
    values = plate(x, mask) do xi, m
        m > 0 ? 2xi : -xi
    end
    return values
end
end

@testset "cached bound preparation reuses the plan and compiled residual" begin
    C = SharedPreparationFixture
    data, q, scale = [2., 3.], [.5, -.2], 1.7
    samples = collect(1.:5)
    cache = PreparationCache()

    # The residual (weights, normalizer, the plate) is value-independent here:
    # a second binding reruns only the prefix and shares the compiled callable.
    fill!(C.calls, 0)
    k1 = prepare!(cache, C.explicit; bound = (; data))
    @test C.calls == [1, 0, 0]
    @test k1(samples, q, scale) == C.opaque(samples, data, q, scale)
    fill!(C.calls, 0)
    k2 = prepare!(cache, C.explicit; bound = (; data = 2data))
    @test C.calls == [1, 0, 0]
    @test k2.f === k1.f
    @test typeof(k2) === typeof(k1)
    @test k2(samples, q, scale) == C.opaque(samples, 2data, q, scale)
    @test k1(samples, q, scale) == C.opaque(samples, data, q, scale)
    @test k2(samples, q, scale) == prepare(C.explicit; bound = (; data = 2data))(samples, q, scale)
    @test length(cache) == 1

    # Another bound port set is its own entry, again shared across bindings.
    fill!(C.calls, 0)
    k3 = prepare!(cache, C.explicit; bound = (; data, q, scale))
    @test C.calls == [1, 1, 1]
    k4 = prepare!(cache, C.explicit; bound = (; data = 2data, q = 3q, scale))
    @test C.calls == [2, 2, 2]
    @test k4.f === k3.f
    @test k3(samples) == C.opaque(samples, data, q, scale)
    @test k4(samples) == C.opaque(samples, 2data, 3q, scale)
    @test length(cache) == 2

    # A binding of differently TYPED data on the same ports reuses the entry
    # (no re-planning, same prefix kernel). Its residual is lowered once for the
    # type, here to the same compiled body.
    fill!(C.calls, 0)
    k5 = prepare!(cache, C.explicit; bound = (; data = [2, 3]))
    @test C.calls == [1, 0, 0]
    @test k5.f === k1.f
    @test k5(samples, q, scale) == C.opaque(samples, [2, 3], q, scale)
    @test k1(samples, q, scale) == C.opaque(samples, data, q, scale)
    @test length(cache) == 2

    # A binding that hoists nothing the residual reads returns one kernel.
    w1 = prepare!(cache, C.explicit; want = :w, bound = (; data))
    w2 = prepare!(cache, C.explicit; want = :w, bound = (; data = 2data))
    @test w1 === w2
    @test w1(samples, q, scale) == q .* scale

    # The graph-level form.
    g = Graph()
    x = value!(g, :x, Float64)
    d = value!(g, :d, Vector{Float64})
    s = value!(g, :s, Float64)
    r = value!(g, :r, Float64)
    add!(g; inputs = (d,), outputs = (s,), op = sum)
    add!(g; inputs = (x, s), outputs = (r,), op = *)
    gk1 = prepare!(cache, g; have = (x, d), want = (r,), bound = (d => [1.0, 2.0],))
    gk2 = prepare!(cache, g; have = (x, d), want = (r,), bound = (d => [5.0, 5.0],))
    @test gk1(2.0) == 6.0 && gk2(2.0) == 20.0
    @test gk2.f === gk1.f
    # Bound-port validation is the same as `prepare`'s and caches nothing.
    @test_throws ArgumentError prepare!(cache, g; have = (x, d), want = (r,), bound = (s => 1.0,))
    @test_throws ArgumentError prepare!(cache, g; have = (x, d), want = (r,),
                                        bound = (d => [1.0], d => [2.0]))
end

@testset "cached bound preparation with a spliced prepared child" begin
    F = CachedBoundFixture
    cache = PreparationCache()
    data, q = [1.0, 2.0, 3.0], [2.0, 0.5, 1.0]
    F.calls[] = 0
    k1 = prepare!(cache, F.nested; bound = (; data))
    @test F.calls[] == 1
    @test k1(q) == sum((data .^ 2) .* q)
    k2 = prepare!(cache, F.nested; bound = (; data = 2data))
    @test F.calls[] == 2
    @test k2.f === k1.f
    @test k2(q) == sum(((2data) .^ 2) .* q)
    @test k1(q) == sum((data .^ 2) .* q)
    # The readable residual reports the new binding's constant.
    @test any(recipe -> recipe.op isa ReactiveKernels._BoundConstant &&
                        recipe.op.value == (2data) .^ 2, k2.plan.recipes)
end

module CachedBoundPlanFixture
using ReactiveKernels
struct LatticePlan
    shifts::Vector{Int}
end
struct ExactPlan
    rows::Matrix{Int}
end
count_of(plan::LatticePlan) = length(plan.shifts)
count_of(plan::ExactPlan) = size(plan.rows, 1)
offsets(plan::LatticePlan) = plan.shifts
offsets(plan::ExactPlan) = vec(sum(plan.rows; dims = 2))
const child = prepare(@kernel weighted_child(o, amounts) = begin
    r = o .* amounts
    return r
end)
@kernel dosing(plan, amounts) = begin
    n = count_of(plan)
    o = offsets(plan)
    weights = if n == 0
        Float64[]
    else
        child(o, amounts)
    end
    total = sum(weights; init = 0.0)
    return total
end
end

@testset "cached bound preparation across bound value types and a lazy arm" begin
    F = CachedBoundPlanFixture
    cache = PreparationCache()
    plans = (F.LatticePlan([1, 3, 4]), F.ExactPlan([1 2; 3 4]), F.LatticePlan(Int[]), F.ExactPlan([0 1; 1 1; 2 2]))
    amounts = ([1.0, 2.0, 3.0], [0.5, 0.25], Float64[], [1.0, 1.0, 1.0])
    kernels = [prepare!(cache, F.dosing; bound = (; plan)) for plan in plans]
    for (plan, a, k) in zip(plans, amounts, kernels)
        @test k(a) == prepare(F.dosing; bound = (; plan))(a)
        @test k(a) == sum(F.offsets(plan) .* a; init = 0.0)
    end
    @test all(k -> k.f === first(kernels).f, kernels)
    @test length(cache) == 1
end

# The ShinyRK simulation graph with its superposition plate authored inline:
# a bound schedule fixes the plate's domain and unit response, the dose
# amounts stay live. A plate with a bound-only cell value, which the
# inner-plate pass specializes only on a domain longer than one lane.
module InlinePlateFixture
using ReactiveKernels
struct LatticePlan
    nobs::Int
    shifts::Vector{Int}
    lags::Vector{Float64}
end
row_index(observation, plan::LatticePlan, i) = observation - plan.shifts[i]
dose_slots(plan::LatticePlan) = eachindex(plan.shifts)
observation_domain(plan::LatticePlan) = 1:plan.nobs
@kernel simulation(kernel, plan, amounts::Vector{Float64}) = begin
    units::Vector{Float64} = exp.(-kernel.k .* plan.lags)
    weights::Vector{Float64} = amounts .* kernel.F
    observations = observation_domain(plan)
    concentration::Vector{Float64} = plate(observations) do o
        sum((weights[i] * get(units, row_index(o, plan, i), 0.0) for i in dose_slots(plan)); init = 0.0)
    end
    total = sum(concentration)
    return total
end
schedule(n, doses; offset = 0) =
    LatticePlan(n, collect(offset .+ 3 .* (1:doses)), collect(0.1 .* (0:(n - 1))))
reference(kernel, plan, amounts) = sum(
    sum((amounts[i] * kernel.F * get(exp.(-kernel.k .* plan.lags), o - plan.shifts[i], 0.0)
         for i in eachindex(plan.shifts)); init = 0.0) for o in 1:plan.nobs)
@kernel scaled(x::Vector{Float64}, data) = begin
    values = plate(x, data) do xi, d
        c = exp(d)
        xi * c
    end
    return values
end
end

# An inline plate the inner-plate pass leaves alone rebinds to new bound array
# lengths through the one compiled residual, as the same plate in a prepared
# child does; the pass still decides every binding, so a binding it rewrites is
# specialized and the next binding it declines reuses the template (snag
# inline-plate-reb-7387f072: templates keyed on bound array sizes re-lowered
# the ShinyRK simulation graph at every new schedule length and kept one
# template per length).
@testset "bound preparation shares an inline plate's residual across lengths" begin
    F = InlinePlateFixture
    kernel = (; k = 0.3, F = 0.8)
    fresh(spec, bound) = prepare(plan(spec);
        bound = ReactiveKernels._kernel_bound_pairs(spec, bound))
    kernels = map([(40, 3, 0), (42, 3, 0), (40, 3, 1), (57, 5, 0), (8, 1, 2)]) do (n, doses, offset)
        schedule = F.schedule(n, doses; offset)
        k = prepare(F.simulation; bound = (; kernel, plan = schedule))
        amounts = collect(1.0:doses)
        @test k(amounts) == fresh(F.simulation, (; kernel, plan = schedule))(amounts)
        @test k(amounts) ≈ F.reference(kernel, schedule, amounts)
        k
    end
    # One compiled residual (the template's lowering) for every length.
    @test all(k -> k.f === first(kernels).f && k.ast === first(kernels).ast, kernels)
    entries = collect(values(F.simulation.graph.preparations.cache.bound))
    @test length(entries) == 1
    @test only(values(only(entries).templates)) isa ReactiveKernels._BoundTemplate
    @test length(only(entries).fused) == 1
    @test all(r -> !(r.op isa ReactiveKernels._BoundConstant),
              only(values(only(entries).fused)))
    # The same through a caller-owned cache. A kernel with parameters of another type is
    # lowered once more, here to the same compiled body.
    cache = PreparationCache()
    k1 = prepare!(cache, F.simulation; bound = (; kernel, plan = F.schedule(30, 2)))
    k2 = prepare!(cache, F.simulation; bound = (; kernel = (; k = 1, F = 2), plan = F.schedule(31, 2)))
    @test k2.f === k1.f && k2.ast !== k1.ast
    @test k2([1.0, 2.0]) ≈ F.reference((; k = 1, F = 2), F.schedule(31, 2), [1.0, 2.0])
    k3 = prepare!(cache, F.simulation; bound = (; kernel, plan = F.schedule(33, 3)))
    @test k3.ast === k1.ast
    @test length(only(values(cache.bound)).templates) == 2

    # Specialized (array data) and unspecialized (tuple data, which the pass
    # does not cache) bindings interleaved: each follows the pass's verdict for
    # its own values. A one-lane array binding is specialized too: the cached
    # value serves every cell the live argument expands it to.
    declined = []
    for (x, data) in (([1.0, 2.0, 3.0], [0.1, 0.2, 0.3]), ([1.0, 2.0, 3.0, 4.0], (0.5,)),
                      ([1.0, 2.0], [0.0, 1.0]), ([2.0, 5.0], (0.25,)),
                      ([1.0, 2.0, 3.0, 4.0], [0.5]))
        k = prepare(F.scaled; bound = (; data))
        @test k(x) == x .* exp.(data)
        @test k(x) == fresh(F.scaled, (; data))(x)
        data isa Tuple ? push!(declined, k) :
            @test any(r -> r.op isa ReactiveKernels._AuthoredPlateOp &&
                           length(r.inputs) > 2, k.plan.recipes)
    end
    @test declined[2].ast === declined[1].ast
end

module AliasPlateFixture
using ReactiveKernels
@kernel scaled(x, s::Float64) = begin
    t = s
    values = plate(x, t) do xi, ti
        xi * ti
    end
    total = sum(values)
    return total
end
end

# A plate that reads a bound value through an undeclared alias label (`t = s`,
# BRM's `z_prior_scale = scale`) narrows the label within its class's declared
# type. The label used to become `t::Number` beside `s::Float64`, a second
# declaration in one alias class: a graph rebuilt from the residual (RKPPL's
# factor catalogue) kept it, and `merge` refused it with `cannot merge
# structural aliases for value :t` (snag selective-fresh-96f7fe96).
@testset "a bound plate operand read through an alias keeps its class's type" begin
    F = AliasPlateFixture
    k = prepare(F.scaled; bound = (; s = 0.5))
    @test k([1.0, 2.0]) == 1.5
    g = k.plan.graph
    labels = [v for r in k.plan.recipes if r.op isa ReactiveKernels._AuthoredPlateOp
              for v in r.inputs if v.name === :t]
    @test !isempty(labels)
    @test all(v -> ReactiveKernels.valtype(v) ==
                   ReactiveKernels.valtype(g.values[ReactiveKernels.canon_id(g, v.id)]), labels)
    rebuilt = ReactiveKernels.Graph(copy(g.values), ReactiveKernels.Recipe[],
        Dict{ReactiveKernels.ValueId,Vector{Int}}(), copy(g.aliases), g.version, nothing)
    for r in k.plan.recipes
        ReactiveKernels._add_recipe!(rebuilt, r.inputs, r.outputs, r.op, r.cost,
            r.cse_key, r.effectful, r.source)
    end
    names = [:x, :s, :total]
    spec = ReactiveKernels.KernelSpec(rebuilt, Dict(n => F.scaled.ports[n] for n in names),
        names, [:x, :s], [:total], nothing)
    @test merge(spec, spec) isa ReactiveKernels.KernelSpec
end

module FirstRebindingFixture
using ReactiveKernels, Test
square(data) = data .^ 2
@kernel warm(data, q) = begin
    b = square(data)
    total = sum(b .* q)
    return total
end
@kernel fresh(data, q) = begin
    b = square(data)
    scaled = 2 .* b
    total = sum(scaled .* q)
    return total
end

# The result vector is also in the storage table. The box for an immutable
# table can disappear while its mutable contents are still reachable.
function binding_refs(kernel)
    refs = WeakRef[]
    for value in kernel.constants
        value === nothing && continue
        push!(refs, WeakRef(value))
        if value isa ReactiveKernels._BoundStorage
            push!(refs, WeakRef(value.groups), WeakRef(value.arrays))
            append!(refs, WeakRef(x) for x in value.arrays)
        end
    end
    refs
end

function check_released(cache, refs)
    @test !isempty(refs)
    GC.@preserve cache begin
        GC.gc()
        GC.gc()
        @test length(cache) > 0
        for ref in refs
            @test ref.value === nothing
        end
    end
end
end

# Rebinding code is not specialized per kernel type, so once any graph has
# rebound in a process, the first rebinding of another graph compiles nothing
# (snag plain-prepare-wi-4cd01ccf: 290 ms and 40 MB once per process for the
# ShinyRK simulation graph). The cache keeps no binding's data.
@testset "cached rebinding compiles nothing and retains no bound data" begin
    F = FirstRebindingFixture
    cache = PreparationCache()
    q = [1.0, 2.0, 3.0]
    for data in ([1.0, 2.0, 3.0], [3.0, 2.0, 1.0])
        @test prepare!(cache, F.warm; bound = (; data))(q) == sum(data .^ 2 .* q)
    end
    k1 = prepare!(cache, F.fresh; bound = (; data = [1.0, 2.0, 3.0]))
    @test k1(q) == 72.0
    data2 = [2.0, 0.0, 1.0]
    # Read both counters before any arithmetic on them: anything compiled
    # between the reads (even `first` on the counter tuple) is counted.
    Base.cumulative_compile_timing(true)
    before = Base.cumulative_compile_time_ns()
    k2 = prepare!(cache, F.fresh; bound = (; data = data2))
    after = Base.cumulative_compile_time_ns()
    Base.cumulative_compile_timing(false)
    compile_ns = first(after) - first(before)
    @test compile_ns == 0
    @test k2.f === k1.f
    @test k2(q) == 14.0
    @test k1(q) == 72.0

    # Neither a template nor an entry keeps the values of the binding it was
    # built from: a dropped kernel's hoisted data is collectable while the
    # cache lives on.
    @noinline function first_binding_hoisted(cache)
        kernel = prepare!(cache, F.fresh; have = (:data, :q), want = :scaled,
                          bound = (; data = [4.0, 5.0]))
        F.binding_refs(kernel)
    end
    hoisted = first_binding_hoisted(cache)
    @test prepare!(cache, F.fresh; have = (:data, :q), want = :scaled,
                   bound = (; data = [1.0, 1.0]))(q) == [2.0, 2.0]
    F.check_released(cache, hoisted)
end

module PrefixProgramsFixture
using ReactiveKernels
square(data) = data .^ 2
@kernel scaled(data, q) = begin
    b = square(data)
    doubled = 2 .* b
    total = sum(doubled .* q)
    return total
end
# A value whose type the value walk cannot infer concretely.
pick(q) = q[1] > 0 ? 1 : 1.0
@kernel mixed(data, q::Vector{Float64}) = begin
    b = square(data)
    t = pick(q)
    total = sum(b .* q) * t
    return total
end
end

# A frontend that keeps a data store per binding (`_data_cache`, as RKPPL's
# queries do) runs part of a bound entry's data prefix for each binding. The
# entry keeps each part's program, as it keeps its whole prefix kernel, so a
# later binding prepares none of them again. The kernels of one template share
# their program, and a clean value walk of it is not repeated; a walk that
# finds values runs again to report them (todo 1p0mbg6).
@testset "a bound entry keeps its data-prefix programs and clean value walks" begin
    F = PrefixProgramsFixture
    q = [1.0, 2.0, 3.0]
    bind(spec, data) = prepare(spec; bound = (; data),
                               _data_cache = ReactiveKernels._DataValues(spec.graph))
    k1 = bind(F.scaled, [1.0, 2.0, 3.0])
    entry = only(values(ReactiveKernels._graph_preparations(F.scaled.graph).bound))
    programs = entry.prefixes.kernels
    @test length(programs) == 1
    program = only(values(programs))
    k2 = bind(F.scaled, [3.0, 2.0, 1.0])
    @test only(values(programs)) === program
    @test k1(q) == 2 * sum([1.0, 4.0, 9.0] .* q)
    @test k2(q) == 2 * sum([9.0, 4.0, 1.0] .* q)
    # Element types do not split the entry; the kept prefix program serves them too.
    k3 = bind(F.scaled, Float32[1, 1, 2])
    @test only(values(programs)) === program
    @test k3(q) ≈ 2 * sum([1.0, 1.0, 4.0] .* q)

    @test k2.ast === k1.ast
    types = (Vector{Float64},)
    _, key = ReactiveKernels._clean_walk_key(k2, types)
    @test isempty(ReactiveKernels._uninferred_values(k2, types))
    @test ReactiveKernels._walked_clean(k2.ast, key)
    @test isempty(ReactiveKernels._uninferred_values(k1, types))
    # Another world is another key.
    @test !ReactiveKernels._walked_clean(k2.ast, (key[1], key[2], key[3] + 1))

    m = @test_logs (:warn,) match_mode=:any bind(F.mixed, [1.0, 2.0, 3.0])
    _, mixed_key = ReactiveKernels._clean_walk_key(m, types)
    for _ in 1:2
        found = ReactiveKernels._uninferred_values(m, types)
        @test length(found) == 1
        @test !ReactiveKernels._walked_clean(m.ast, mixed_key)
    end
end

# The testset above warms the rebinding path on another graph first. The first
# rebinding in a FRESH process must compile nothing too: the path is in the
# package image, not compiled by whichever rebinding comes first (snag
# first-rebinding-64d82bfc: 41 ms and 0.55 MB once per process on the ShinyRK
# simulation graph, for a residual with or without an authored plate). Neither
# does a second plate structure: its plate keys are compared by the method that
# compares every structure's (`_ShapeKey`), not by one compiled for its own.
@testset "the first rebinding in a fresh process compiles nothing" begin
    fixture = raw"""
        using ReactiveKernels
        square(data) = data .^ 2
        @kernel plain(data, q) = begin
            b = square(data)
            total = sum(b .* q)
            return total
        end
        # An inline plate over a bound domain whose cells read a live value:
        # the inner-plate pass runs on every binding and leaves it alone.
        @kernel plated(data, q) = begin
            b = square(data)
            observations::UnitRange{Int} = 1:length(b)
            values::Vector{Float64} = plate(observations) do t
                b[t] * q[t]
            end
            total = sum(values)
            return total
        end
        # Another plate structure: two cached columns and a longer cell.
        @kernel plated2(data, q) = begin
            b = square(data)
            c = exp.(data)
            observations::UnitRange{Int} = 1:length(b)
            values::Vector{Float64} = plate(observations) do t
                b[t] * q[t] + c[t] * q[t]^2 - log(q[t])
            end
            total = sum(values)
            return total
        end
        spec = Dict("plain" => plain, "plated" => plated, "plated2" => plated2)[ARGS[1]]
        function first_rebinding(spec)
            q = [1.0, 2.0, 3.0]
            k1 = prepare(spec; bound = (; data = [1.0, 2.0, 3.0]))
            # Read both counters before any arithmetic on them.
            Base.cumulative_compile_timing(true)
            before = Base.cumulative_compile_time_ns()
            k2 = prepare(spec; bound = (; data = [3.0, 2.0, 1.0]))
            after = Base.cumulative_compile_time_ns()
            Base.cumulative_compile_timing(false)
            (first(after) - first(before), k2.f === k1.f, k1(q), k2(q))
        end
        compile_ns, shared, value1, value2 = first_rebinding(spec)
        entry = only(values(ReactiveKernels._graph_preparations(spec.graph).bound))
        print(join((compile_ns, shared, value1, value2, entry.plates), ","))
        """
    # Package-image native code is not used under coverage or without images.
    options = Base.JLOptions()
    if options.code_coverage != 0 || options.use_pkgimages == 0
        @test_skip "package-image native code is not in use"
    else
        project = Base.active_project()
        squares = (1.0 + 8.0 + 27.0, 9.0 + 8.0 + 3.0)
        for (name, plates, expected) in
            (("plain", false, squares), ("plated", true, squares),
             ("plated2", true, (36 + exp(1) + 4exp(2) + 9exp(3) - log(6),
                                20 + exp(3) + 4exp(2) + 9exp(1) - log(6))))
            out = read(`$(Base.julia_cmd()) --startup-file=no --project=$project -e $fixture $name`,
                       String)
            compile_ns, shared, value1, value2, has_plates = split(out, ",")
            @test parse(Int, compile_ns) == 0
            @test shared == "true"
            @test parse(Float64, value1) ≈ first(expected)
            @test parse(Float64, value2) ≈ last(expected)
            @test has_plates == string(plates)
        end
    end
end

module PlainBoundFixture
using ReactiveKernels
const calls = Ref(0)
basis(data) = (calls[] += 1; data .^ 2)
@kernel spec(samples, data, q) = begin
    b = basis(data)
    w = q .* 2
    values = plate(samples) do x
        x * sum(b) + sum(w)
    end
    return values
end
end

# Plain `prepare(…; bound)` reuses the value-independent work of earlier
# bindings through a cache the graph holds; no caller-owned cache is needed
# (snag plain-prepare-wi-4cd01ccf).
@testset "plain bound preparation reuses the graph's earlier bindings" begin
    B = PlainBoundFixture
    data, q = [2., 3.], [.5, -.2]
    samples = collect(1.:5)
    expected(data) = samples .* sum(data .^ 2) .+ sum(q .* 2)
    fresh(bound) = prepare(plan(B.spec);
        bound = ReactiveKernels._kernel_bound_pairs(B.spec, bound))
    B.calls[] = 0
    k1 = prepare(B.spec; bound = (; data))
    k2 = prepare(B.spec; bound = (; data = 2data))
    @test B.calls[] == 2
    @test k2.f === k1.f
    @test typeof(k2) === typeof(k1)
    @test k1(samples, q) == fresh((; data))(samples, q) == expected(data)
    @test k2(samples, q) == fresh((; data = 2data))(samples, q) == expected(2data)
    @test k1(samples, q) == expected(data)
    @test length(B.spec.graph.preparations.cache) == 1

    # Another boundary of the same graph is its own entry; a residual that
    # reads no bound value is one kernel for every binding.
    w1 = prepare(B.spec; want = :w, bound = (; data))
    @test w1 === prepare(B.spec; want = :w, bound = (; data = 2data))
    @test w1(samples, q) == q .* 2
    @test length(B.spec.graph.preparations.cache) == 2

    # A spliced prepared child and a lazy arm over differently typed bindings.
    F = CachedBoundFixture
    nested = [prepare(F.nested; bound = (; data = d)) for d in ([1.0, 2.0], [3.0, 4.0])]
    @test nested[2].f === nested[1].f
    @test nested[2]([2.0, 0.5]) == 9.0 * 2.0 + 16.0 * 0.5
    P = CachedBoundPlanFixture
    for plan_data in (P.LatticePlan([1, 3, 4]), P.ExactPlan([1 2; 3 4]), P.LatticePlan(Int[]))
        amounts = fill(0.5, P.count_of(plan_data))
        @test prepare(P.dosing; bound = (; plan = plan_data))(amounts) ==
            sum(P.offsets(plan_data) .* amounts; init = 0.0)
    end

    # A value-dependent residual still specializes per binding.
    x = [1.0, 2.0, 3.0, 4.0]
    for mask in ([1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        @test prepare(F.masked; bound = (; mask))(x) ==
            [m > 0 ? 2xi : -xi for (xi, m) in zip(x, mask)]
    end

    # The graph form; a mutation of the graph starts afresh.
    g = Graph()
    xv = value!(g, :x, Float64)
    d = value!(g, :d, Vector{Float64})
    s = value!(g, :s, Float64)
    r = value!(g, :r, Float64)
    add!(g; inputs = (d,), outputs = (s,), op = sum)
    add!(g; inputs = (xv, s), outputs = (r,), op = *)
    gk1 = prepare(g; have = (xv, d), want = (r,), bound = (d => [1.0, 2.0],))
    gk2 = prepare(g; have = (xv, d), want = (r,), bound = (d => [5.0, 5.0],))
    @test gk1(2.0) == 6.0 && gk2(2.0) == 20.0
    @test gk2.f === gk1.f
    old = g.preparations
    r2 = value!(g, :r2, Float64)
    add!(g; inputs = (r,), outputs = (r2,), op = -)
    @test prepare(g; have = (xv, d), want = (r2,), bound = (d => [1.0, 1.0],))(3.0) == -6.0
    @test g.preparations !== old && g.preparations.version == g.version
    @test length(g.preparations.cache) == 1

    # A pass that is not a singleton (a closure) is not retained.
    h = Graph()
    hx = value!(h, :x, Float64)
    hd = value!(h, :d, Vector{Float64})
    hs = value!(h, :s, Float64)
    hr = value!(h, :r, Float64)
    add!(h; inputs = (hd,), outputs = (hs,), op = sum)
    add!(h; inputs = (hx, hs), outputs = (hr,), op = *)
    offset = Ref(0)
    closure_pass = ast -> (offset[] += 1; ast)
    @test prepare(h; have = (hx, hd), want = (hr,), passes = (closure_pass,),
                  bound = (hd => [1.0, 2.0],))(2.0) == 6.0
    @test offset[] == 1
    @test h.preparations === nothing
    # An empty binding is the ordinary unbound preparation.
    @test prepare(h; have = (hx, hs), want = (hr,), bound = ())(2.0, 3.0) == 6.0
    @test h.preparations === nothing

    # Rebinding through the graph keeps no binding's data either.
    @noinline function plain_first_binding_hoisted()
        kernel = prepare(FirstRebindingFixture.fresh; have = (:data, :q),
                         want = :scaled, bound = (; data = [6.0, 7.0]))
        FirstRebindingFixture.binding_refs(kernel)
    end
    hoisted = plain_first_binding_hoisted()
    graph_cache = FirstRebindingFixture.fresh.graph.preparations.cache
    @test prepare(FirstRebindingFixture.fresh; have = (:data, :q), want = :scaled,
                  bound = (; data = [1.0, 2.0]))([0.0, 0.0]) == [2.0, 8.0]
    FirstRebindingFixture.check_released(graph_cache, hoisted)
    @test FirstRebindingFixture.fresh.graph.preparations.cache === graph_cache
end

module DeclaredBoundFixture
using ReactiveKernels
@kernel typed(x::Float64, weights::Vector{Float64}, shift::Float64) = begin
    total = x * sum(weights) + shift
    return total
end
end

# Every binding checks its ports against their authored declarations, a cached
# rebinding included. The declarations are read from the graph's values once
# per graph version and kept with the cache's plans; before, every rebinding
# read every value of the graph once per bound port (snag
# rk-prepare-rebin-ce03e635).
@testset "a rebinding checks declared ports against one index per graph version" begin
    D = DeclaredBoundFixture
    RK = ReactiveKernels
    declared(T) = RK._AuthoredDeclaration(T, :input)
    # The index holds, for every value, what the single lookup returns.
    function index_agrees(g)
        index = RK._authored_declarations(g)
        all(RK._authored_boundary_declarations(index, g, v) ==
            RK._authored_boundary_declarations(g, v) for v in values(g.values))
    end
    spec = D.typed
    @test index_agrees(spec.graph)
    @test length(RK._authored_declarations(spec.graph)) == 3

    k1 = prepare(spec; bound = (; weights = [1.0, 2.0], shift = 0.5))
    cache = RK._graph_preparations(spec.graph)
    kept = only(values(cache.declarations))
    @test kept == RK._authored_declarations(spec.graph)
    k2 = prepare(spec; bound = (; weights = [3.0, 4.0], shift = 1.5))
    @test only(values(cache.declarations)) === kept
    @test k2.f === k1.f
    @test k1(2.0) == 6.5 && k2(2.0) == 15.5
    # The index is not a cache entry.
    @test length(cache) == 1
    # The checks themselves stay, on a first and on a repeated refusal, and a
    # refused binding leaves the entry usable.
    for _ in 1:2
        @test_throws MethodError prepare(spec; bound = (; weights = [3, 4], shift = 1.5))
        @test_throws MethodError prepare(spec; bound = (; weights = [3.0], shift = 1))
    end
    @test prepare(spec; bound = (; weights = [3.0], shift = 1.0))(2.0) == 7.0
    @test only(values(cache.declarations)) === kept && length(cache) == 1

    # Values that structural CSE made one class share their declarations: a
    # binding of the undeclared one is checked against the other's.
    a = Graph()
    ax = value!(a, :x, Float64)
    ay = value!(a, :y, Float64)
    s1 = value!(a, :s1, Float64)
    s2 = value!(a, :s2, Float64; declaration = declared(Float64))
    out = value!(a, :out, Float64)
    add!(a; inputs = (ax,), outputs = (s1,), op = abs, cse_key = :magnitude)
    add!(a; inputs = (ax,), outputs = (s2,), op = abs, cse_key = :magnitude)
    add!(a; inputs = (s1, ay), outputs = (out,), op = *)
    @test RK.canon_id(a, s2.id) == s1.id
    @test index_agrees(a)
    @test RK._authored_boundary_declarations(RK._authored_declarations(a), a, s1) ==
          [declared(Float64)]
    for _ in 1:2
        @test prepare(a; have = (s1, ay), want = (out,), bound = (s1 => 2.0,))(3.0) == 6.0
        @test_throws MethodError prepare(a; have = (s1, ay), want = (out,), bound = (s1 => 2,))
    end

    # A caller-owned cache keeps one index per graph version, so a declaration
    # added to the graph is enforced on the next binding.
    g = Graph()
    x = value!(g, :x, Float64)
    d = value!(g, :d, Vector{Float64}; declaration = declared(Vector{Float64}))
    s = value!(g, :s, Float64)
    r = value!(g, :r, Float64)
    add!(g; inputs = (d,), outputs = (s,), op = sum)
    add!(g; inputs = (x, s), outputs = (r,), op = *)
    owned = PreparationCache()
    for cached in (false, true), _ in 1:2
        bind(have, want, bound) = cached ? prepare!(owned, g; have, want, bound) :
                                           prepare(g; have, want, bound)
        @test bind((x, d), (r,), (d => [1.0, 2.0],))(2.0) == 6.0
        @test_throws MethodError bind((x, d), (r,), (d => [1, 2],))
    end
    @test length(owned.declarations) == 1
    e = value!(g, :e, Float64; declaration = declared(Float64))
    r2 = value!(g, :r2, Float64)
    add!(g; inputs = (r, e), outputs = (r2,), op = +)
    for cached in (false, true), _ in 1:2
        bind(bound) = cached ?
            prepare!(owned, g; have = (x, d, e), want = (r2,), bound) :
            prepare(g; have = (x, d, e), want = (r2,), bound)
        @test bind((d => [1.0, 2.0], e => 0.5))(2.0) == 6.5
        @test_throws MethodError bind((d => [1.0, 2.0], e => 1))
        @test_throws MethodError bind((d => [1, 2], e => 0.5))
    end
    @test length(owned.declarations) == 2
end

@testset "cached bound preparation specializes a value-dependent residual per binding" begin
    F = CachedBoundFixture
    cache = PreparationCache()
    x = [1.0, 2.0, 3.0, 4.0]
    for mask in ([1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0])
        cached = prepare!(cache, F.masked; bound = (; mask))
        expected = [m > 0 ? 2xi : -xi for (xi, m) in zip(x, mask)]
        @test cached(x) == expected
        @test cached(x) == prepare(F.masked; bound = (; mask))(x)
    end
    @test length(cache) == 1
end

module BoundVectorizeFixture
using ReactiveKernels
@kernel model(q, b, amount, subjects, d) = begin
    theta = q[1:2]
    pred = plate(subjects) do s
        d[s] * theta[1] + b[s] * amount + theta[2]
    end
    return pred
end
@kernel summary(pred) = begin
    lo = minimum(pred)
    hi = maximum(pred)
    return lo, hi
end
const graph = compose(model, summary)
end

# `vectorize` of a kernel rebound from a cached template lowers and compiles
# nothing: it rebuilds the position drivers of an earlier binding around its
# own constants (snag rebinding-a-comp-d03576ab: each `vectorize` lowered and
# compiled the whole composed graph several times, about 330 ms per design,
# while the rebinding `prepare` took under a millisecond).
@testset "vectorize of a rebound kernel reuses the earlier bindings' drivers" begin
    F = BoundVectorizeFixture
    have = (:q, :b, :amount, :subjects, :d)
    want = (:lo, :hi, :pred)
    batched = (:q, :b)
    designs = ((; subjects = collect(1:4), d = [0.5, 1.0, 1.5, 2.0]),
               (; subjects = collect(1:6), d = collect(0.25:0.25:1.5)),
               (; subjects = [4, 3, 2, 1], d = [2.0, 1.0, 3.0, 4.0]))
    positions = 5
    q = reshape(collect(range(-1.0, 1.0; length = 3positions)), 3, positions)
    b = reshape(collect(range(0.1, 2.0; length = 6positions)), 6, positions)
    amount = 0.7
    unbound = prepare(F.graph; have, want)
    modes = ((false, nothing), (true, nothing),
             (false, NativeScheduling(chunk_size = 2)),
             (true, NativeScheduling(chunk_size = 2)))
    for (reuse, schedule) in modes
        readers = map(designs) do design
            cut = prepare(F.graph; have, want, bound = design)
            reader = vectorize(cut; batched, reuse, schedule)
            oracle = vectorize(unbound; batched, reuse, schedule)
            @test reader(q, b, amount) ==
                  oracle(q, b, amount, design.subjects, design.d)
            reader
        end
        # Later bindings share the first one's lowered drivers.
        @test all(r -> code_expr(r) === code_expr(first(readers)), readers)
        @test all(r -> typeof(r) === typeof(first(readers)), readers)
        if reuse
            # Each `vectorize` still returns an independent borrowed instance.
            borrowed = first(readers)(q, b, amount)
            snapshot = deepcopy(borrowed)
            last(readers)(q, b, amount)
            @test borrowed == snapshot
        end
    end

    # A later rebinding's `vectorize` compiles nothing.
    cut = prepare(F.graph; have, want, bound = first(designs))
    vectorize(cut; batched, reuse = true, schedule = NativeScheduling(chunk_size = 2))
    rebound = prepare(F.graph; have, want, bound = designs[2])
    # The plate reads only the cached entries of `d`, so the residual kernel
    # drops the bound `d` itself; the binding still rebinds the template.
    @test rebound.f === cut.f
    # Read both counters before any arithmetic on them.
    Base.cumulative_compile_timing(true)
    before = Base.cumulative_compile_time_ns()
    reader = vectorize(rebound; batched, reuse = true,
                       schedule = NativeScheduling(chunk_size = 2))
    after = Base.cumulative_compile_time_ns()
    Base.cumulative_compile_timing(false)
    @test first(after) - first(before) == 0
    @test reader(q, b, amount) ==
          vectorize(unbound; batched)(q, b, amount, designs[2].subjects, designs[2].d)

    # Differently typed data on the same ports: its own lowering, still right.
    typed = (; subjects = collect(1:4), d = [1, 2, 3, 4])
    @test vectorize(prepare(F.graph; have, want, bound = typed); batched)(q, b, amount) ==
          vectorize(unbound; batched)(q, b, amount, typed.subjects, typed.d)

    # Through a caller-owned cache as well.
    cache = PreparationCache()
    cached = map(designs) do design
        reader = vectorize(prepare!(cache, F.graph; have, want, bound = design); batched)
        @test reader(q, b, amount) ==
              vectorize(unbound; batched)(q, b, amount, design.subjects, design.d)
        reader
    end
    @test code_expr(last(cached)) === code_expr(first(cached))

    # The kept drivers retain no binding's values: the drivers below are
    # lowered from the first `Float32` binding (a key not seen above), and its
    # data is collectable once its kernel and reader are dropped.
    function first_binding_data(batched)
        # Locals: the testset's own `cut` and `reader` must not hold them.
        local d = Float32[9, 8, 7, 6]
        local cut = prepare(F.graph; have, want, bound = (; subjects = collect(1:4), d))
        local reader = vectorize(cut; batched, reuse = true,
                                 schedule = NativeScheduling(chunk_size = 2))
        reader(q, b, amount)
        WeakRef(d)
    end
    data = first_binding_data(batched)
    later = (; subjects = [2, 1, 4, 3], d = Float32[1, 2, 3, 4])
    reader = vectorize(prepare(F.graph; have, want, bound = later); batched,
                       reuse = true, schedule = NativeScheduling(chunk_size = 2))
    @test reader(q, b, amount) ==
          vectorize(unbound; batched)(q, b, amount, later.subjects, later.d)
    # A worker thread stays on the last task it finished until it gets another
    # one, and that task holds the reader it ran. Every thread gets a task of
    # its own, so that only the package could still hold the first data.
    Threads.@threads :static for _ in 1:Threads.nthreads()
        sum(abs2, rand(8))
    end
    GC.gc(); GC.gc()
    @test data.value === nothing
end

# A binding prepared on exemplars, as RKPPL's sampler prepares one, takes the
# graph's bound cache too, keyed on the exemplars' call signature: a later
# binding of the same ports and signature runs only its data prefix and
# shares the first binding's compiled residual (snag
# rkppl-smc-with-d-80655b87: each such binding planned, lowered and compiled
# afresh, about 85 ms of a three-coefficient regression's preparation).
@testset "an exemplar-typed binding rebinds the graph's bound template" begin
    F = BoundVectorizeFixture
    have = (:q, :b, :amount, :subjects, :d)
    want = (:lo, :hi, :pred)
    designs = ((; subjects = collect(1:4), d = [0.5, 1.0, 1.5, 2.0]),
               (; subjects = collect(1:6), d = collect(0.25:0.25:1.5)),
               (; subjects = [4, 3, 2, 1], d = [2.0, 1.0, 3.0, 4.0]))
    q = [-1.0, 0.0, 1.0]
    b = collect(range(0.1, 2.0; length = 6))
    amount = 0.7
    unbound = prepare(F.graph; have, want)
    exemplars = (q, b, amount)
    kernels = map(designs) do design
        kernel = prepare(F.graph; have, want, bound = design, exemplars)
        @test kernel(q, b, amount) == unbound(q, b, amount, design.subjects, design.d)
        kernel
    end
    @test all(k -> k.f === first(kernels).f, kernels)
    @test all(k -> ReactiveKernels._exact_signature(k) ===
                   Tuple{Vector{Float64},Vector{Float64},Float64}, kernels)
    # The uncached preparation of the plan gives the same values.
    p = ReactiveKernels.plan(F.graph; have, want)
    port(name) = p.have[findfirst(v -> v.name === name, p.have)]
    for design in designs
        bound = (port(:subjects) => design.subjects, port(:d) => design.d)
        @test prepare(p; bound, exemplars)(q, b, amount) ==
              prepare(F.graph; have, want, bound = design, exemplars)(q, b, amount)
    end
    # Another exemplar signature is another entry, typed for its own exemplars.
    other = prepare(F.graph; have, want, bound = designs[1], exemplars = (q, b, 1))
    @test ReactiveKernels._exact_signature(other) ===
          Tuple{Vector{Float64},Vector{Float64},Int}
    @test other(q, b, 1) == unbound(q, b, 1, designs[1].subjects, designs[1].d)
    @test prepare(F.graph; have, want, bound = designs[2], exemplars).f ===
          first(kernels).f
end

module RewrittenPlateFixture
using ReactiveKernels
# The cell's `c` reads bound data only, so the inner-plate pass caches it per
# binding and rewrites the plate to read the cached values.
@kernel model(q, x, data) = begin
    theta = q[1] + q[2]
    values = plate(x, data) do xi, d
        c = exp(d)
        xi * c * theta
    end
    total = sum(values)
    return values, total
end
end

# A residual the inner-plate pass rewrites by caching cell values is shared
# too: the rewritten plate is kept per decision, so a later binding has the
# same plan up to its cached values and reuses the compiled residual and its
# vectorized drivers (snag rebinding-a-comp-d03576ab: such a graph prepared,
# lowered and compiled its residual and drivers again for every design).
@testset "rebinding a residual whose plates the pass rewrites" begin
    F = RewrittenPlateFixture
    have = (:q, :x, :data)
    unbound = prepare(F.model; have, want = (:values, :total))
    datas = ([0.1, 0.2, 0.3], [0.5, -0.5, 1.0, 2.0], [1.0, 2.0, 3.0])
    kernels = map(datas) do data
        x = collect(1.0:length(data))
        k = prepare(F.model; have, want = (:values, :total), bound = (; data))
        @test any(r -> r.op isa ReactiveKernels._AuthoredPlateOp && length(r.inputs) > 2,
                  k.plan.recipes)
        @test k([0.25, 0.5], x) == unbound([0.25, 0.5], x, data)
        k
    end
    @test all(k -> k.f === first(kernels).f && k.ast === first(kernels).ast, kernels)
    # The pass keeps its decisions with the rewrites, so a later binding that
    # decides alike only evaluates its cached cell values and records no
    # further analysis (snag rebinding-a-prep-661c4370).
    entry = only(values(ReactiveKernels._graph_preparations(F.model.graph).bound))
    rewrites = only(values(entry.rewrites))
    recorded = length(rewrites.analyses)
    @test recorded > 0
    prepare(F.model; have, want = (:values, :total), bound = (; data = [2.0, 4.0]))
    @test length(rewrites.analyses) == recorded

    positions = 4
    q = reshape(collect(range(-1.0, 1.0; length = 2positions)), 2, positions)
    for (reuse, schedule) in ((false, nothing), (true, NativeScheduling(chunk_size = 2)))
        readers = map(datas) do data
            x = collect(1.0:length(data))
            k = prepare(F.model; have, want = (:values, :total), bound = (; data))
            reader = vectorize(k; batched = :q, reuse, schedule)
            @test reader(q, x) == vectorize(unbound; batched = :q)(q, x, data)
            reader
        end
        @test all(r -> code_expr(r) === code_expr(first(readers)), readers)
    end

    # Neither the plate rewrites nor the templates keep a binding's cached
    # values: the first binding's data is collectable once dropped.
    function first_binding_data()
        local data = [7.0, 8.0, 9.0]
        local k = prepare(F.model; have, want = (:values, :total), bound = (; data))
        local reader = vectorize(k; batched = :q, reuse = true,
                                 schedule = NativeScheduling(chunk_size = 2))
        reader(q, [1.0, 2.0, 3.0])
        WeakRef(data)
    end
    data = first_binding_data()
    later = [0.0, 1.0, 0.0]
    @test vectorize(prepare(F.model; have, want = (:values, :total), bound = (; data = later));
                    batched = :q)(q, [1.0, 2.0, 3.0]) ==
          vectorize(unbound; batched = :q)(q, [1.0, 2.0, 3.0], later)
    GC.gc(); GC.gc()
    @test data.value === nothing
end

module DirectCallFixture
using ReactiveKernels
@kernel mixture(x, centres, log_weights) = begin
    score = -0.5 .* (x .- centres) .^ 2 .+ log_weights
    peak = maximum(score)
    total = peak + log(sum(exp.(score .- peak)))
end
@kernel square(x) = begin
    y = x * x
end
@kernel shifted(x, y = 2.0) = begin
    out = 3.0 * (x + y)
end
positive(x) = (x > 0 || throw(ArgumentError("x must be positive")); nothing)
end

# A positional call of a spec keeps its prepared kernel in the graph's cache.
# It prepared on every call before: 1.0 ms per call of a five-input mixture
# kernel against 0.36 µs for a held `prepare(spec)` (snag
# direct-call-of-a-30927f43).
@testset "a positional KernelSpec call prepares once per graph version" begin
    D = DirectCallFixture
    spec = D.mixture
    x, c, lw = [0.1, 0.2], [0.0, 1.0], log.([0.4, 0.6])
    expected = prepare(spec)(x, c, lw)
    @test spec(x, c, lw) == expected
    cache = ReactiveKernels._graph_preparations(spec.graph)
    kernel = only(values(cache.kernels))
    for _ in 1:3
        @test spec(x, c, lw) == expected
    end
    @test ReactiveKernels._graph_preparations(spec.graph) === cache
    @test only(values(cache.kernels)) === kernel
    @test ReactiveKernels._kernel_direct_callable(spec) === kernel
    # Other argument types call the same kernel, which Julia specializes.
    @test spec(Float32[0.1, 0.2], c, lw) ≈ expected
    @test only(values(cache.kernels)) === kernel
    # A view with another boundary shares the graph and keeps its own kernel.
    peak = spec(; want = :peak)
    @test peak(x, c, lw) == prepare(spec; want = :peak)(x, c, lw)
    @test length(cache.kernels) == 2
    # A preparation setting is part of the key.
    ReactiveKernels._with_simplify(!ReactiveKernels._simplify()) do
        @test spec(x, c, lw) == expected
    end
    @test length(cache.kernels) == 3
    @test spec(x, c, lw) == expected
    @test length(cache.kernels) == 3

    # Positional defaults still apply over the kept kernel.
    @test D.shifted(1.0) == 9.0 && D.shifted(1.0, 1.0) == 6.0
    @test length(ReactiveKernels._graph_preparations(D.shifted.graph).kernels) == 1

    # A mutation of the graph prepares afresh: the check added after the
    # first call runs on the next one.
    square = D.square
    @test square(-2.0) == 4.0
    old = square.graph.preparations
    ReactiveKernels.input_check!(square, :x, D.positive, :x)
    @test_throws ArgumentError square(-2.0)
    @test square(3.0) == 9.0
    @test square.graph.preparations !== old
    @test length(square.graph.preparations.cache.kernels) == 1
end

module BindingOrderFixture
using ReactiveKernels
@kernel score(x, offsets, y, weights) = begin
    baseline = sum(offsets) - 3sum(weights)
    result = x * baseline + y
    return result
end
@kernel aliased(raw, scale, shift) = begin
    left = copy(raw)
    right = left
    total = scale * sum(right) + shift
    return total
end
end

@testset "the bound port set is independent of pair order" begin
    spec = BindingOrderFixture.score
    for cache in (nothing, PreparationCache())
        bind(data) = cache === nothing ? prepare(spec; bound = data) :
                                         prepare!(cache, spec; bound = data)
        k1 = bind((weights = [2.0], offsets = 1:4))
        offsets = view([0, 3, 0, 5], 2:2:4)
        k2 = bind((; offsets, weights = zeros(Int, 2, 0)))
        @test Tuple(v.name for v in inputs(k2)) == (:x, :y)
        @test k2(2, 5) == 21
        @test k1(2, 5) == 13
        # `sum(offsets) - 3 * sum(weights)` is an `Int` with these weights, a `Float64` with the
        # first: another type, so another program, here with the same compiled body. In either
        # order the types of the first share its program.
        @test k2.f === k1.f && k2.ast !== k1.ast
        k3 = bind((; offsets = 2:6, weights = [1.0]))
        @test k3(2, 5) == 39
        @test k3.ast === k1.ast
        kept = cache === nothing ? ReactiveKernels._graph_preparations(spec.graph) : cache
        @test length(kept) == 1
        @test offsets == [3, 5]
    end

    # Graph bindings can repeat a port. Keep the caller's pairs in place
    # and check even duplicates that disappear from the cache key.
    cache = PreparationCache()
    have = (spec[:x], spec[:offsets], spec[:y], spec[:weights])
    bindpairs(bound) = prepare!(cache, spec.graph; have, want = (spec[:result],), bound)
    pairs = [spec[:weights] => [2], spec[:offsets] => [10], spec[:weights] => [2]]
    saved = deepcopy(pairs)
    @test bindpairs(pairs)(2, 5) == 13
    @test pairs == saved
    @test bindpairs(reverse(pairs[1:2]))(2, 5) == 13
    @test length(cache) == 1
    @test_throws ArgumentError bindpairs([pairs[1:2]; spec[:weights] => [3]])
end

@testset "direct calls distinguish repeated inputs from distinct aliases" begin
    spec = BindingOrderFixture.aliased
    repeated = extract(spec; have = (:left, :left, :scale, :shift))
    aliases = extract(spec; have = (:left, :right, :scale, :shift))
    x = [2, 3]
    @test repeated(x, 2, 1) == 11
    @test aliases(x, copy(x), 2, 1) == prepare(aliases)(x, x, 2, 1) == 11
    @test_throws ArgumentError aliases(x, [3, 2], 2, 1)
    @test repeated(x, 2, 1) == 11

    cache = PreparationCache()
    k1 = prepare!(cache, aliases; bound = (shift = 1, right = x))
    k2 = prepare!(cache, aliases; bound = (right = [3], shift = 7))
    @test k1(x, 2) == 11
    @test k2([3], 2) == 13
    @test_throws ArgumentError k2(x, 2)
    @test length(cache) == 1
    other = prepare!(cache, aliases; bound = (shift = 1, left = x))
    @test first(inputs(other)).name === :right
    @test length(cache) == 2
    both = prepare!(cache, aliases; bound = (shift = 1, left = x, right = copy(x)))
    @test both(2) == 11
    @test_throws ArgumentError prepare!(cache, aliases; bound = (right = [3], shift = 7, left = x))
    @test length(cache) == 3
end

module BindingCacheTests
using ReactiveKernels, Test
import Enzyme

# Count the two stages separately. The second is an authored indexing
# expression whose input is internal to the child, never a parent port.
const sorts = Ref(0)
const gathers = Ref(0)
ordered(a) = (sorts[] += 1; sort(a))
struct Take
    n::Int
end
function Base.getindex(a::Vector{Float64}, take::Take)
    gathers[] += 1
    a[1:take.n]
end

@kernel segment(a, take, x) = begin
    sorted = ordered(a)
    chosen = sorted[take]
    total = sum(chosen)
    result = total * x^2
    return result
end
@kernel score(rows, selections, x::Float64) = begin
    terms = plate(rows, selections) do row, selection
        segment(row, selection, x)
    end
    total = sum(terms)
    return total
end

function check(rows, selections, cache)
    map(rows, selections) do a, take
        prepare(segment; bound = (; a, take), binding_cache = cache)(1.0)
    end
end
counts() = (sorts[], gathers[])
reset() = (sorts[] = gathers[] = 0)
derivative(f, x) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
                                    Enzyme.Active(x))[1][1]

@testset "one binding across a child and its enclosing plate" begin
    rows = [[3., 1., 2.], [8.], Float64[]]
    selections = Take.([2, 1, 0])
    original = deepcopy(rows)
    bound = (; rows, selections)
    reset()
    @test check(rows, selections, nothing) == [3., 8., 0.]
    @test counts() == (3, 3)
    plain = prepare(score; bound)
    @test counts() == (6, 6)

    reset()
    cache = BindingCache()
    @test check(rows, selections, cache) == [3., 8., 0.]
    @test counts() == (3, 3)
    cached = prepare(score; bound, binding_cache = cache)
    @test counts() == (3, 3)
    @test cached.f === plain.f
    @test isempty(ReactiveKernels._uninferred_values(cached, (Float64,)))
    store = ReactiveKernels._DataValues(score.graph)
    @test prepare(score; bound, binding_cache = cache, _data_cache = store)(1.) == 11.
    @test counts() == (3, 3)
    for x in (-0.5, 0.0, 2.0)
        @test cached(x) == plain(x) == 11x^2
        @test derivative(cached, x) == derivative(plain, x) == 22x
    end
    @test prepare(score; bound, binding_cache = cache)(2.) == 44.
    @test counts() == (3, 3)
    @test rows == original

    # A missing row, a new selection on a known row and a duplicate.
    more = (; rows = [rows[1], [4., 1.], copy(rows[1])], selections = Take.([1, 2, 1]))
    @test prepare(score; bound = more, binding_cache = cache)(1.) == 7.
    @test counts() == (4, 5)
    @test check(more.rows, more.selections, cache) == [1., 5., 1.]
    @test counts() == (4, 5)
    @test cached(2.) == 44.
    p = plan(segment)
    pair = (port(segment, :a) => rows[1], port(segment, :take) => selections[1])
    @test prepare(p; bound = pair, binding_cache = cache)(2.) == 12.
    @test counts() == (4, 5)

    # Each new binding computes its own values. The evaluation loop and
    # callable are independent of the number and length of the rows.
    for n in (0, 1, 41, 3)
        data = (; rows = [[Float64(i), -1.] for i in 1:n], selections = fill(Take(2), n))
        reset()
        k = prepare(score; bound = data, binding_cache = BindingCache())
        @test counts() == (n, n)
        expected = 4 * sum(i - 1 for i in 1:n; init = 0)
        @test k(2.) == expected
        @test counts() == (n, n)
        @test k.ast === cached.ast
        @test derivative(k, 2.) == expected
    end
    reset()
    @test prepare(score; bound, binding_cache = BindingCache())(-1.) == 11.
    @test counts() == (3, 3)
    @test rows == original
end

@traceable function positive(a)
    a > 0 || throw(ArgumentError("expected positive data"))
    a * a
end
@kernel checked(a, x) = begin
    y = positive(a)
    result = y + x
    return result
end
@kernel guarded(a, on, x) = begin
    y = on ? a[1] : 0.0
    result = y + x
    return result
end

function shifted(offset)
    @kernel shift(a, x) = begin
        term = ordered(a .+ offset)
        result = sum(term) + x
        return result
    end
end

@testset "binding identity, input checks and guarded failures" begin
    cache = BindingCache()
    reset()
    first, second = shifted(1.), shifted(2.)
    for (spec, offset) in ((first, 1.), (second, 2.), (first, 1.))
        k = prepare(spec; bound = (; a = [1., 2.]), binding_cache = cache)
        @test k(0.) == 3 + 2offset
    end
    @test counts() == (2, 0)
    reset()
    for a in ([1., 2.], [1, 2], [1., 2.])
        k = prepare(segment; bound = (; a, take = [1]), binding_cache = cache)
        @test k(1.) == 1
    end
    @test counts() == (2, 0)
    # Even a frontend that also retains graph-local intermediates must
    # run an ordinary check after an ignored failure on the same input.
    for store in (nothing, ReactiveKernels._DataValues(checked.graph))
        options = (; bound = (; a = -2.), binding_cache = cache, _data_cache = store)
        @test prepare(checked; options..., on_error = :ignore)(3.) == 7.
        @test_throws ArgumentError prepare(checked; options...)
    end
    bad = (; rows = [[1.]], selections = [Take(1)], x = 1)
    @test_throws MethodError prepare(score; bound = bad, binding_cache = cache)
    g = prepare(guarded; bound = (; a = Float64[]), binding_cache = cache)
    @test g(false, 2.) == 2.
    @test_throws BoundsError g(true, 2.)
    @test g(false, 4.) == 4.
    reset()
    for _ in 1:2
        @test_throws BoundsError prepare(segment; bound = (; a = [1.], take = Take(2)),
                                         binding_cache = cache)
    end
    @test counts() == (1, 2)
end

# Neither the program kept by the graph nor a prepared child retains the
# binding cache. The child retains just its own bound values.
function released()
    cache = BindingCache()
    k = prepare(segment; bound = (; a = [1., 2.], take = Take(2)), binding_cache = cache)
    WeakRef(cache.tables), k
end
@testset "cache lifetime" begin
    ref, k = released()
    GC.gc(true)
    @test ref.value === nothing
    @test k(1.) == 3.
end
end
