using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test
import LogDensityProblems

# A sampler prepared on another binding of one build takes everything but
# that binding's data from the build's earlier bindings: RK's bound template
# (the plan, its data-only prefix and compiled residual), the non-allocating
# program of that residual, and the differentiated program of its gradient.
# Each binding still evaluates its own data prefix, seeds its own buffers and
# owns them. Before, every binding prepared all three afresh: about 0.2 s of
# each batch of RKPPLBench's batched SMC (`update_smc` on a target prepared
# from the cumulative rows), against 5 ms now (snag rkppl-smc-with-d-80655b87).

const _RP_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const _RP_MODEL = @rkppl begin
    beta[1:P] .~ Normal.(0, s0)
    y .~ Normal.(X * beta, 1.0)
end

function _rp_data(n)
    X = hcat(ones(n), sin.(1:n), cos.(0.5 .* (1:n)))
    (; X, y = X * [0.5, -1.0, 2.0] .+ 0.1 .* sin.(3 .* (1:n)))
end
_rp_plan(n) = (d = _rp_data(n); _RP_MODEL(; P = 3, s0 = 2.0, X = d.X) | (; y = d.y))

# Bypass the model memo for the independent construction control.
function _rp_fresh_build(plan)
    layout = assign_layout(plan)
    def = kernel_expr(plan, layout)
    spec = ReactiveKernelsPPL._fresh_build_spec(def, layout)
    (; spec, layout, program = ReactiveKernelsPPL._program_identity(def))
end

_rp_nonallocating(built, plan, u) = Base.invokelatest(ReactiveKernels.prepare_nonallocating,
    ReactiveKernels._kernel_latest_prepared(
        prepare_query(built, plan, :sampler; exemplars = (u,))), u)

@testset "a sampler on another binding of one build reuses its preparation" begin
    u = zeros(3)
    sizes = (40, 100, 7, 250)
    built = build_kernel(_rp_plan(first(sizes)))
    points = ([0.3, -0.2, 1.1], [-1.0, 0.4, 0.0], [2.0, 2.0, -3.0])
    for n in sizes
        plan = _rp_plan(n)
        rebound = prepare_sampler(built, plan, u; backend = _RP_BACKEND)
        own = prepare_sampler(_rp_fresh_build(plan), plan, u; backend = _RP_BACKEND)
        for x in points
            v1, g1 = LogDensityProblems.logdensity_and_gradient(rebound, x)
            v2, g2 = LogDensityProblems.logdensity_and_gradient(own, x)
            @test v1 === v2
            @test g1 == g2
        end
    end

    # The bindings share one compiled residual, one non-allocating program and
    # one differentiated program; each owns its step buffers.
    kernels = [ReactiveKernels._kernel_latest_prepared(
        prepare_query(built, _rp_plan(n), :sampler; exemplars = (u,))) for n in sizes]
    @test all(k -> k.f === first(kernels).f, kernels)
    nonallocating = [_rp_nonallocating(built, _rp_plan(n), u) for n in sizes]
    first_na = first(nonallocating)
    for k in nonallocating[2:end]
        @test getfield(k, :f) === getfield(first_na, :f)
        @test getfield(k, :ast) === getfield(first_na, :ast)
        @test all(i -> getfield(k, :caches)[i] === nothing ||
                       getfield(k, :caches)[i] !== getfield(first_na, :caches)[i],
                  eachindex(getfield(k, :caches)))
    end
    # Interleaved calls keep each binding's values: the buffers are not shared.
    for (k, n) in zip(nonallocating, sizes), x in points
        plan = _rp_plan(n)
        @test Base.invokelatest(k, x) ===
              Base.invokelatest(_rp_nonallocating(_rp_fresh_build(plan), plan, u), x)
    end
    operators = [Base.invokelatest(prepare_ad, k, _RP_BACKEND, u; active = :unconstrained)
                 for k in nonallocating]
    @test all(op -> typeof(op.call) === typeof(first(operators).call), operators)
end

# Bounds with finite and infinite entries split the transform's plates by
# which arms each element takes. A binding whose elements take the same arms,
# whichever elements and however many, reuses the same three programs: the
# arm programs are kept per arms taken, and the lanes, the gathered bounds and
# the lane counts are bound data (snag rkppl-prepare-sa-d2494734: EpiNow2's
# `params .~ restricted.(Flat.(), params_lower, params_upper)` prepared its
# whole sampler again for every daily binding, 3-5 s each).
const _RP_BOUNDED = @rkppl begin
    theta[1:P] .~ restricted.(Normal.(0, 2), lo, hi)
    y .~ Normal.(theta[g], 1.0)
end
_rp_bounded_plan(lo, hi, g) =
    _RP_BOUNDED(; P = length(lo), lo, hi, g) | (; y = 0.25 .* sin.(1:length(g)))

@testset "bindings whose bounds take the same arms share the sampler's programs" begin
    # Each binding has unbounded, lower-bounded, upper-bounded and two-sided
    # elements, in another order and number.
    bindings = (
        ([-Inf, 0.0, -Inf, -1.0], [Inf, Inf, 2.0, 1.0], [1, 2, 3, 4, 4, 1]),
        ([0.5, -Inf, -2.0, -Inf, -Inf, 0.0], [Inf, 1.0, 3.0, Inf, Inf, 4.0],
         [6, 5, 4, 3, 2, 1, 1, 2]),
        ([-1.0, -Inf, -Inf, 2.0, -Inf], [1.0, 0.0, Inf, Inf, Inf], [5, 1, 3]))
    point(lo, hi) = [isfinite(l) && isfinite(h) ? 0.3 : isfinite(l) ? -0.4 :
                     isfinite(h) ? 0.6 : 1.2 for (l, h) in zip(lo, hi)]
    built = build_kernel(_rp_bounded_plan(first(bindings)...))
    kernels = Any[]
    nonallocating = Any[]
    for (lo, hi, g) in bindings
        plan = _rp_bounded_plan(lo, hi, g)
        u = zeros(length(lo))
        rebound = prepare_sampler(built, plan, u; backend = _RP_BACKEND)
        own = prepare_sampler(_rp_fresh_build(plan), plan, u; backend = _RP_BACKEND)
        for x in (u, point(lo, hi), -point(lo, hi))
            v1, g1 = LogDensityProblems.logdensity_and_gradient(rebound, x)
            v2, g2 = LogDensityProblems.logdensity_and_gradient(own, x)
            @test v1 === v2
            @test g1 == g2
        end
        push!(kernels, ReactiveKernels._kernel_latest_prepared(
            prepare_query(built, plan, :sampler; exemplars = (u,))))
        push!(nonallocating, _rp_nonallocating(built, plan, u))
    end
    @test first(kernels).rebinding !== nothing
    @test all(k -> k.rebinding === first(kernels).rebinding, kernels)
    @test all(k -> k.f === first(kernels).f, kernels)
    @test all(k -> getfield(k, :f) === getfield(first(nonallocating), :f), nonallocating)
    operators = [Base.invokelatest(prepare_ad, k, _RP_BACKEND, zeros(length(lo));
                                   active = :unconstrained)
                 for (k, (lo, _, _)) in zip(nonallocating, bindings)]
    @test all(op -> typeof(op.call) === typeof(first(operators).call), operators)

    # Elements that are all unbounded take one arm: another program, still
    # the rebound build's values.
    lo, hi, g = fill(-Inf, 3), fill(Inf, 3), [1, 2, 3]
    plan = _rp_bounded_plan(lo, hi, g)
    x = [0.2, -0.1, 0.4]
    v1, g1 = LogDensityProblems.logdensity_and_gradient(
        prepare_sampler(built, plan, zeros(3); backend = _RP_BACKEND), x)
    v2, g2 = LogDensityProblems.logdensity_and_gradient(
        prepare_sampler(_rp_fresh_build(plan), plan, zeros(3); backend = _RP_BACKEND), x)
    @test v1 === v2
    @test g1 == g2
end

# Under `nonallocating = :auto` the sampler decides on the ordinary program's
# lowering and prepares only the non-allocating program: no binding compiles
# the ordinary residual, which nothing would run. An ordinary query of the
# same build compiles it later, and its bindings share the non-allocating
# program the samplers prepared.
@testset "the default sampler compiles no ordinary residual" begin
    PPL = ReactiveKernelsPPL
    u = zeros(3)
    sizes = (40, 100)
    built = _rp_fresh_build(_rp_plan(first(sizes)))
    entries() = collect(values(ReactiveKernels._graph_preparations(
        PPL._sampler_build(built, _rp_plan(first(sizes))).spec.graph).bound))
    ordinary() = count(t -> t isa ReactiveKernels._BoundTemplate,
                       (t for e in entries() for t in values(e.templates)))
    samplers = [prepare_sampler(built, _rp_plan(n), u; backend = _RP_BACKEND) for n in sizes]
    @test all(s -> s.kernel isa ReactiveKernels.NonAllocatingKernel, samplers)
    @test getfield(samplers[2].kernel, :f) === getfield(samplers[1].kernel, :f)
    @test sum(e -> length(e.selected), entries()) == 1
    @test ordinary() == 0
    points = ([0.3, -0.2, 1.1], [-1.0, 0.4, 0.0])
    for (s, n) in zip(samplers, sizes)
        explicit = prepare_sampler(built, _rp_plan(n), u; backend = _RP_BACKEND,
                                   nonallocating = true)
        @test getfield(explicit.kernel, :f) === getfield(s.kernel, :f)
        for x in points
            v1, g1 = LogDensityProblems.logdensity_and_gradient(s, x)
            v2, g2 = LogDensityProblems.logdensity_and_gradient(explicit, x)
            @test v1 === v2
            @test g1 == g2
        end
    end
    @test ordinary() == 1
end

@testset "a retained regression build refreshes bound response scales" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        y .~ Normal.(a .+ b .* x, s)
    end
    function data(n, shift)
        x = cos.(0.3 .* (1:n))
        y = sin.(0.2 .* (1:n))
        s = 0.6 .+ abs.(x .+ shift)
        (; x, y, s)
    end
    # The first pair changes only the scale at the same length. The remaining
    # bindings exercise a different row count and an empty observation.
    bindings = [data(17, 0.0), data(17, 0.8), data(39, -0.3), data(0, 0.0)]
    plans = [model(; d.x, d.s) | (; d.y) for d in bindings]
    u = zeros(2)
    built = build_kernel(first(plans))
    samplers = [prepare_sampler(built, p, u; backend = _RP_BACKEND) for p in plans]
    fresh = [prepare_sampler(_rp_fresh_build(p), p, u; backend = _RP_BACKEND) for p in plans]
    # Hold every sampler live and revisit earlier bindings after later calls.
    for point in ([0.2, -1.2], [-0.7, 0.4]), i in (1, 3, 2, 4, 1)
        d = bindings[i]
        residual = (d.y .- point[1] .- point[2] .* d.x) ./ d.s
        value = -(length(d.y) + 2) * log(2pi) / 2 - sum(log, d.s; init=0.0) -
            (sum(abs2, residual) + sum(abs2, point)) / 2
        grad = [sum(residual ./ d.s), sum(residual .* d.x ./ d.s)] - point
        v, g = LogDensityProblems.logdensity_and_gradient(samplers[i], point)
        vf, gf = LogDensityProblems.logdensity_and_gradient(fresh[i], point)
        @test v === vf
        @test g == gf
        @test v ≈ value
        @test g ≈ grad
    end
    kernels = [ReactiveKernels._kernel_latest_prepared(
        prepare_query(built, p, :sampler; exemplars = (u,))) for p in plans[1:3]]
    @test first(kernels).rebinding !== nothing
    @test all(k -> k.rebinding === first(kernels).rebinding, kernels)
    steps = [_rp_nonallocating(built, p, u) for p in plans[1:3]]
    for k in steps[2:end]
        @test getfield(k, :ast) === getfield(first(steps), :ast)
        @test all(zip(getfield(k, :caches), getfield(first(steps), :caches))) do (a, b)
            a === nothing || a !== b
        end
    end
end

@noinline function _rp_transient_owner()
    model = deepcopy(_RP_MODEL)
    d = _rp_data(11)
    plan = model(; P=3, s0=2.0, X=d.X) | (; y=d.y)
    build_kernel(plan)
    return plan, WeakRef(model.builds)
end

_rp_extra_check(u) = length(u) == 1 || throw(ArgumentError("this build requires one coordinate"))

@testset "repeated model lowerings share sampler work and own their public graphs" begin
    PPL = ReactiveKernelsPPL
    model = deepcopy(_RP_MODEL)
    binding(m, n) = (d = _rp_data(n); m(; P=3, s0=2.0, X=d.X) | (; y=d.y))
    plans = [binding(model, n) for n in (27, 41, 27)]
    # First callers may arrive together. Each still receives its own ports.
    jobs = [Threads.@spawn build_kernel(p) for p in plans]
    builds = fetch.(jobs)
    shared = PPL._sampler_build(first(builds), first(plans)).spec
    @test all(PPL._sampler_build(b, p).spec === shared for (b,p) in zip(builds,plans))
    @test all(b -> b.spec !== shared, builds)
    @test allunique([b.spec.unconstrained.id for b in builds])
    @test builds[1].layout !== builds[2].layout
    u = [0.1, -0.6, 0.3]
    samplers = [prepare_sampler(b,p,u; backend=_RP_BACKEND) for (b,p) in zip(builds,plans)]
    for i in (1,2,3,1)
        d = _rp_data((27,41,27)[i])
        r = d.y - d.X * u
        value, gradient = LogDensityProblems.logdensity_and_gradient(samplers[i],u)
        @test value ≈ -(length(r)+3)*log(2pi)/2 - 3*log(2) - sum(abs2,u)/8 - sum(abs2,r)/2
        @test gradient ≈ d.X' * r - u/4
    end

    # A shape check added by one caller changes that sampler alone.
    ReactiveKernels.input_check!(builds[1].spec, :unconstrained, _rp_extra_check, :unconstrained)
    @test PPL._sampler_build(builds[1],plans[1]).spec === builds[1].spec
    @test_throws "this build requires one coordinate" begin
        edited = prepare_sampler(builds[1],plans[1],u; backend=_RP_BACKEND)
        edited(u)
    end
    @test prepare_sampler(builds[2],plans[2],u; backend=_RP_BACKEND)(u) == samplers[2](u)
    # A plan keeps its model's owner while the plan lives (below: "a plan keeps
    # its model's owner after the caller drops the model").
    plan_without_model, owner = _rp_transient_owner()
    GC.gc(true)
    @test owner.value isa PPL._ModelBuilds
    @test build_kernel(plan_without_model).layout.total == 3
    other = deepcopy(model)
    @test other.builds.entry === nothing
    otherplan = binding(other, 41)
    otherbuild = build_kernel(otherplan)
    @test PPL._sampler_build(otherbuild,otherplan).spec !== shared
    @test PPL._sampler_build(builds[2],otherplan).spec === builds[2].spec
    # Capture compatibility must use the actual lexical owner. Quoted data
    # and user functions have their normal evaluation and lifetime.
    @test !PPL._build_source!(Dict{GlobalRef,Any}(), QuoteNode([true,false]))
    @test !PPL._build_source!(Dict{GlobalRef,Any}(), QuoteNode(let b=1; x -> b+x end))
    @test !PPL._build_source!(Dict{GlobalRef,Any}(), Expr(:call,GlobalRef(Module(gensym()),:f),1))
end

# A model lowered in its author's module calls library functions through that
# module (`M.size`, and `M.softmax` with `using LogExpFunctions`). Those are the
# libraries' own functions, so its bindings share the owner's build and sampler
# as a package-only model's do. Before, any such name gave every binding a fresh
# build: Wren's announcement models paid their whole preparation on each one.
@testset "library functions reached through the model's module keep the owner's build" begin
    PPL = ReactiveKernelsPPL
    scope = Module(gensym(:LibraryNames))
    Core.eval(scope, :(using Distributions, ReactiveKernels, ReactiveKernelsPPL, LogExpFunctions))
    model = Core.eval(scope, :(@rkppl begin
        a ~ Normal(0.0, 1.0)
        n = size(x, 1)
        p = softmax(a .* x)
        y .~ Normal.(n .* p, 1.0)
    end))
    binding(n) = (x = sin.(1:n); model(; x) | (; y = cos.(1:n)))
    plans = [binding(n) for n in (5, 9)]
    builds = [build_kernel(p) for p in plans]
    shared = PPL._sampler_build(builds[1], plans[1]).spec
    @test shared === model.builds.entry.spec
    @test PPL._sampler_build(builds[2], plans[2]).spec === shared
    @test builds[1].spec !== builds[2].spec
    for (b, p) in zip(builds, plans), a in (-0.4, 0.9)
        own = prepare_sampler(_rp_fresh_build(p), p, [a]; backend = _RP_BACKEND)
        sampler = prepare_sampler(b, p, [a]; backend = _RP_BACKEND)
        value, gradient = LogDensityProblems.logdensity_and_gradient(sampler, [a])
        expected, expected_gradient = LogDensityProblems.logdensity_and_gradient(own, [a])
        @test value ≈ expected rtol = 1e-12
        @test gradient ≈ expected_gradient rtol = 1e-12
    end
    # Only a constant naming a library's own singleton function qualifies: the
    # author's functions and other values keep their evaluation and lifetime.
    Core.eval(scope, :(own(v) = 2v; alias = sin))
    accepts(name) = PPL._build_source!(Dict{GlobalRef,Any}(), GlobalRef(scope, name))
    @test accepts(:size) && accepts(:softmax)
    @test !accepts(:own) && !accepts(:alias) && !accepts(:unbound_name)
end

@testset "a rebound caller-owned kernel is evaluated in its defining module" begin
    scope = Module(gensym(:Rebinding))
    Core.eval(scope, :(using Distributions, ReactiveKernels, ReactiveKernelsPPL))
    model = Core.eval(scope, quote
        @kernel twice(x) = begin
            result = 2 .* x
        end
        @kernel thrice(x) = begin
            result = 3 .* x
        end
        active = twice
        @rkppl begin
            a ~ Normal(0.0, 1.0)
            mu = active(a .+ x)
            y .~ Normal.(mu, 1.0)
        end
    end)
    x, y = [0.3,-0.2,0.7], [0.1,0.6,-0.3]
    function bind_sampler()
        p = model(; x) | (; y)
        prepare_sampler(build_kernel(p), p, [0.0]; backend = _RP_BACKEND)
    end
    first_query = bind_sampler()
    Core.eval(scope, :(active = thrice))
    second_query = bind_sampler()
    for (q,k) in ((first_query,2), (second_query,3), (first_query,2))
        a = 0.7
        r = y .- k .* (a .+ x)
        v, g = LogDensityProblems.logdensity_and_gradient(q,[a])
        @test v ≈ logpdf(Normal(),a) + sum(logpdf.(Normal(),r))
        @test only(g) ≈ k*sum(r) - a
    end
end

@testset "pins supplied at binding time keep the model owner" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        offset ~ Normal(0, 1)
        y .~ Normal.(a + offset, 1.0)
    end
    y = [-0.4, 0.9]
    builds = map((0.2, -1.3)) do offset
        plan = model(; offset) | (; y)
        @test ReactiveKernelsPPL._structural_cache(plan).model_builds === model.builds
        built = build_kernel(plan)
        q = prepare_sampler(built, plan, [0.3]; backend = _RP_BACKEND)
        v, g = LogDensityProblems.logdensity_and_gradient(q, [0.3])
        @test v ≈ logpdf(Normal(), 0.3) + sum(logpdf.(Normal(0.3 + offset), y))
        @test only(g) ≈ sum(y .- (0.3 + offset)) - 0.3
        ReactiveKernelsPPL._sampler_build(built, plan).spec
    end
    @test builds[1] === builds[2]
end

@noinline function _rp_cached_build(cache)
    plan = _rp_plan(13)
    built = build_kernel(plan; cache)
    prepare_sampler(built, plan, zeros(3); backend = _RP_BACKEND)
    WeakRef(built.spec.graph)
end

@testset "samplers on builds of one KernelBuildCache share a private build" begin
    PPL = ReactiveKernelsPPL
    cache = KernelBuildCache()
    models = (deepcopy(_RP_MODEL), deepcopy(_RP_MODEL))
    binding(m, n) = (d = _rp_data(n); m(; P=3, s0=2.0, X=d.X) | (; y=d.y))
    # Bindings of two separately captured models generate one program.
    plans = [binding(models[1], 27), binding(models[2], 41), binding(models[1], 7)]
    builds = [build_kernel(p; cache) for p in plans]
    @test haskey(cache.entry, :definition)
    @test cache.shared === nothing
    u = zeros(3)
    samplers = [prepare_sampler(b, p, u; backend = _RP_BACKEND) for (b, p) in zip(builds, plans)]
    shared = PPL._sampler_build(builds[1], plans[1]).spec
    @test cache.shared.spec === shared
    @test all(PPL._sampler_build(b, p).spec === shared for (b, p) in zip(builds, plans))
    @test all(b -> b.spec !== shared, builds)
    points = ([0.3, -0.2, 1.1], [-1.0, 0.4, 0.0])
    for (s, p) in zip(samplers, plans)
        own = prepare_sampler(_rp_fresh_build(p), p, u; backend = _RP_BACKEND)
        for x in points
            v1, g1 = LogDensityProblems.logdensity_and_gradient(s, x)
            v2, g2 = LogDensityProblems.logdensity_and_gradient(own, x)
            @test v1 === v2
            @test g1 == g2
        end
    end
    # The samplers share one non-allocating program; each owns its buffers.
    steps = [_rp_nonallocating(PPL._sampler_build(b, p), p, u) for (b, p) in zip(builds, plans)]
    for k in steps[2:end]
        @test getfield(k, :ast) === getfield(first(steps), :ast)
        @test all(zip(getfield(k, :caches), getfield(first(steps), :caches))) do (a, b)
            a === nothing || a !== b
        end
    end

    # An edited public graph prepares its own sampler; the others keep sharing.
    ReactiveKernels.input_check!(builds[2].spec, :unconstrained, _rp_extra_check, :unconstrained)
    @test PPL._sampler_build(builds[2], plans[2]).spec === builds[2].spec
    @test_throws "this build requires one coordinate" begin
        edited = prepare_sampler(builds[2], plans[2], u; backend = _RP_BACKEND)
        edited(u)
    end
    @test prepare_sampler(builds[3], plans[3], u; backend = _RP_BACKEND)(u) == samplers[3](u)

    # Once the handle holds another program, an old build shares the private
    # build it already has, and none is assembled for the old program again.
    other = @rkppl begin
        a ~ Normal(0, 1)
        y ~ Normal(a, 1)
    end
    otherplan = other() | (; y = 0.5)
    otherbuild = build_kernel(otherplan; cache)
    @test PPL._sampler_build(builds[1], plans[1]).spec === shared
    q = prepare_sampler(otherbuild, otherplan, [0.2]; backend = _RP_BACKEND)
    @test q([0.2]) ≈ logpdf(Normal(), 0.2) + logpdf(Normal(0.2, 1), 0.5)
    @test cache.shared.spec !== shared
    @test PPL._sampler_build(builds[1], plans[1]).spec === builds[1].spec
    @test samplers[1](u) == prepare_sampler(builds[1], plans[1], u; backend = _RP_BACKEND)(u)

    # The record of a dropped build goes with its graph.
    graph = _rp_cached_build(KernelBuildCache())
    GC.gc(true)
    @test graph.value === nothing
end

# A query of a preset or of authored values reads a build only through its
# ports' names, as a sampler does. The builds of one KernelBuildCache prepare it
# on the cache's private build, as their samplers do: each binding rebinds the
# preparation the first one made there, and no public graph holds one. A query
# of an edited build prepares on that build's own graph.
@testset "queries on builds of one KernelBuildCache share a private build" begin
    cache = KernelBuildCache()
    binding(m, n) = (d = _rp_data(n); m(; P=3, s0=2.0, X=d.X) | (; y=d.y))
    models = (deepcopy(_RP_MODEL), deepcopy(_RP_MODEL))
    plans = [binding(models[1], 27), binding(models[2], 41), binding(models[1], 7)]
    builds = [build_kernel(p; cache) for p in plans]
    # Preparations made on a graph (an RK bound template per query).
    made(graph) = length(ReactiveKernels._graph_preparations(graph).bound)
    points = ([0.3, -0.2, 1.1], [-1.0, 0.4, 0.0])
    for (k, want) in enumerate((:sampler, :pointwise, (:beta,)))
        queries = [prepare_query(b, p, want) for (b, p) in zip(builds, plans)]
        @test made(cache.shared.spec.graph) == k
        @test all(b -> made(b.spec.graph) == 0, builds)
        for (q, p) in zip(queries, plans)
            own = prepare_query(_rp_fresh_build(p), p, want)
            @test all(x -> isequal(Base.invokelatest(q, x), Base.invokelatest(own, x)), points)
        end
    end

    ReactiveKernels.input_check!(builds[2].spec, :unconstrained, _rp_extra_check, :unconstrained)
    edited = prepare_query(builds[2], plans[2], :sampler)
    @test made(builds[2].spec.graph) == 1
    @test_throws "this build requires one coordinate" Base.invokelatest(edited, first(points))
    prepare_query(builds[3], plans[3], :sampler)
    @test made(builds[3].spec.graph) == 0
end

# Without a cache, the builds of one model's bindings share its owner's private
# build (`_model_build_spec`), and their queries prepare there as their
# samplers do: each binding rebinds the preparation the first one made.
@testset "queries on builds of one model owner share its private build" begin
    model = deepcopy(_RP_MODEL)
    binding(n) = (d = _rp_data(n); model(; P=3, s0=2.0, X=d.X) | (; y=d.y))
    plans = [binding(n) for n in (27, 41, 7)]
    builds = [build_kernel(p) for p in plans]
    owner = model.builds.entry.spec
    made(graph) = length(ReactiveKernels._graph_preparations(graph).bound)
    points = ([0.3, -0.2, 1.1], [-1.0, 0.4, 0.0])
    for (k, want) in enumerate((:sampler, :pointwise, (:beta,)))
        queries = [prepare_query(b, p, want) for (b, p) in zip(builds, plans)]
        @test made(owner.graph) == k
        @test all(b -> made(b.spec.graph) == 0, builds)
        for (q, p) in zip(queries, plans)
            own = prepare_query(_rp_fresh_build(p), p, want)
            @test all(x -> isequal(Base.invokelatest(q, x), Base.invokelatest(own, x)), points)
        end
    end

    ReactiveKernels.input_check!(builds[2].spec, :unconstrained, _rp_extra_check, :unconstrained)
    edited = prepare_query(builds[2], plans[2], :sampler)
    @test made(builds[2].spec.graph) == 1
    @test_throws "this build requires one coordinate" Base.invokelatest(edited, first(points))
    prepare_query(builds[3], plans[3], :sampler)
    @test made(builds[3].spec.graph) == 0
    # Runtime inputs derive ports of the caller's own build, never the owner's.
    prepare_query(builds[3], plans[3], :sampler; inputs = (:X,))
    @test made(owner.graph) == 3
end

# A plan holds its model's owner through its lowering's structural cache, so it
# keeps rebuilding from the owner after the caller drops the model, as with a
# `from_wren` translation. Before, the owner was held weakly: the first
# collection afterwards (an Enzyme preparation is enough) gave every later
# build of the plan a fresh build. Once the plan is gone, the owner goes too.
# Each step runs in a function of its own, so no stack slot keeps a value alive.
@noinline function _rp_dropped_model_plan()
    model = deepcopy(_RP_MODEL)
    d = _rp_data(27)
    return model(; P = 3, s0 = 2.0, X = d.X) | (; y = d.y), WeakRef(model.builds)
end
@noinline _rp_shared_spec(plan) = ReactiveKernelsPPL._sampler_build(build_kernel(plan), plan).spec
@noinline function _rp_owner_of_collected_plan()
    plan, owner = _rp_dropped_model_plan()
    _rp_shared_spec(plan) === owner.value.entry.spec || error("the build did not use its owner")
    return owner
end

@testset "a plan keeps its model's owner after the caller drops the model" begin
    plan, owner = _rp_dropped_model_plan()
    shared = _rp_shared_spec(plan)
    @test shared === owner.value.entry.spec
    GC.gc(true)
    @test owner.value isa ReactiveKernelsPPL._ModelBuilds
    @test _rp_shared_spec(plan) === shared
    released = _rp_owner_of_collected_plan()
    GC.gc(true)
    ReactiveKernelsPPL._structural_cache(_rp_plan(7))   # a lookup drops collected lowerings
    GC.gc(true)
    @test released.value === nothing
end

@testset "a cached build calling other functions prepares on another private build" begin
    PPL = ReactiveKernelsPPL
    cache = KernelBuildCache()
    source = quote
        a ~ Normal(0, 1)
        mu = adjustment(a)
        y ~ Normal(mu, 1)
    end
    data = (; y = 0.0)
    specs = map((1.0, 4.0, 1.0)) do shift
        mod = Module(gensym(:CachedSampler))
        Core.eval(mod, :(const adjustment = $(ReactiveKernels.compile(:(x -> x + $shift)))))
        plan = bind_data(lower_rkppl(source, data; mod, conditioned = (:y,)), data)
        built = build_kernel(plan; cache)
        q = prepare_sampler(built, plan, [0.5]; backend = _RP_BACKEND)
        for a in (0.5, -1.25)
            v, g = LogDensityProblems.logdensity_and_gradient(q, [a])
            @test v ≈ -log(2pi) - (a^2 + (a + shift)^2) / 2
            @test only(g) ≈ -a - (a + shift)
        end
        PPL._sampler_build(built, plan).spec
    end
    @test specs[1] !== specs[2] && specs[2] !== specs[3]
end
