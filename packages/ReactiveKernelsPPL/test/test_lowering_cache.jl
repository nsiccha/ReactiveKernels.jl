using DifferentiationInterface, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test

module LoweringCacheRows
const calls = Ref(0)
function rows(groups, cells, mode)
    calls[] += 1
    mode < 0 && error("invalid partition mode")
    mode == 0 && return collect(eachindex(cells))
    return [findall(==(c), groups) for c in cells]
end
end

@testset "value-aware lowering rechecks computed indices on hits and misses" begin
    ast = quote
        a ~ Normal(0, 1)
        theta = a .+ shift
        indices = rows(g, cells, mode)
        @plate for i in eachindex(cells)
            loc[i] = x[indices[i]] * theta[i]
        end
        @plate for i in eachindex(y)
            y[i] .~ Normal.(loc[i], 1)
        end
    end
    d = (; g=["a","b","b","a","a"], cells=["b","empty","a"],
        x=[0.2,0.5,0.8,1.1,1.4], shift=[-0.2,0.05,0.3],
        y=[[0.1,0.4], Float64[], [-0.2,0.33,0.8]], mode=0)
    cache = LoweringCache()
    lower(data, cache) = lower_rkppl(ast, data; mod=LoweringCacheRows, conditioned=(:y,), cache)
    scalar = lower(d, cache)
    @test length(cache.entries) == 1
    arrays = merge(d, (; mode=1))
    @test typeof(d) === typeof(arrays)
    more = merge(arrays, (; g=[d.g; "c"; "a"], cells=[d.cells; "c"],
        x=[d.x; -0.6; 0.4], shift=[d.shift; -0.1],
        y=[[0.1,0.4], Float64[], [-0.2,0.33,0.8,0.9], [0.4]]))
    programs = Expr[]
    for current in (arrays, more)
        before = LoweringCacheRows.calls[]
        plan = lower(current, cache)
        @test LoweringCacheRows.calls[] == before + 1
        @test length(cache.entries) == 2
        bound = bind_data(plan, current)
        fresh = bind_data(lower(current, nothing), current)
        built = build_kernel(bound)
        @test built.program == build_kernel(fresh).program
        push!(programs, built.program)
        u = [0.1]
        sampler = prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
        value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
        expected = -0.5 * (log(2pi) + only(u)^2)
        derivative = -only(u)
        for (i, cell) in pairs(current.cells)
            x = current.x[findall(==(cell), current.g)]
            residual = current.y[i] .- x .* (only(u) + current.shift[i])
            expected -= (length(x)*log(2pi) + sum(abs2, residual))/2
            derivative += sum(residual .* x)
        end
        @test value ≈ expected
        @test only(grad) ≈ derivative
    end
    @test allequal(programs)
    @test_throws ContractValidationError bind_data(scalar, arrays)
    @test_throws "invalid partition mode" lower(merge(d, (; mode=-1)), cache)
    @test length(cache.entries) == 2
end

@testset "current source and visible callables choose a lowering" begin
    cache = LoweringCache()
    ast = quote
        center = summarize(x)
        a ~ Normal(0, 1)
        mu = a .+ (x .- center)
        y .~ Normal.(mu, 1)
    end
    data = (; x=[2., 3., 8.], y=zeros(3))
    mod = Module(gensym(:Fit))
    lower(caller=mod) = lower_rkppl(ast, data; mod=caller, conditioned=(:y,), cache)
    center(plan) = frozen_values(bind_data(plan, data), :center).values.center
    Core.eval(mod, :(summarize = minimum))
    first_plan = lower()
    @test center(first_plan) == 2
    empty!(first_plan.responses)
    Core.eval(mod, :(summarize = maximum))
    other = Module(gensym(:Fit))
    Core.eval(other, :(summarize = minimum))
    # The previous module now computes 8. A hit must call the current module.
    replay = lower(other)
    @test length(cache.entries) == 1
    @test !isempty(replay.responses) && center(replay) == 2
    @test center(lower()) == 8
    @test length(cache.entries) == 2
    # A closure can refer to an entire fit. It must not enter the cache key.
    Core.eval(mod, :(summarize = let offset = [10.]
        x -> minimum(x) + only(offset)
    end))
    @test center(lower()) == 12
    @test length(cache.entries) == 2
    Core.eval(mod, :(summarize = minimum))
    index = findfirst(st -> Meta.isexpr(st, :(=)) && st.args[1] === :center, ast.args)
    ast.args[index] = :(center = summarize(x) + 1)
    @test center(lower()) == 3
    @test length(cache.entries) == 3
end

@testset "a function the lowering module defines keys its program by identity" begin
    # A builder can emit a helper into its generated module and call it from
    # the program (BRM's `c = constant(scale)`).
    ast = quote
        c = offset_of(scale)
        a ~ Normal(0, 1)
        mu = a .+ (x .- c)
        y .~ Normal.(mu, 1)
    end
    data = (; x=[2., 3., 8.], scale=2.0, y=[0.5, 1.0, 4.0])
    cache = LoweringCache()
    fit = Module(gensym(:RKEmittedModels))
    Core.eval(fit, :(offset_of(s) = 2s))
    lower(caller; cache=cache) = lower_rkppl(ast, data; mod=caller, conditioned=(:y,), cache)
    offset(plan) = frozen_values(bind_data(plan, data), :c).values.c
    @test offset(lower(fit)) == 4
    @test length(cache.entries) == 1
    # Only an actual hit can copy the marker into the returned plan.
    entry = only(values(cache.entries))
    marker = :from_cache => :from_cache
    push!(entry.plan.named_values, marker)
    replay = lower(fit)
    @test pop!(entry.plan.named_values) == marker
    @test pop!(replay.named_values) == marker
    bound = bind_data(replay, data)
    built = build_kernel(bound)
    @test built.program == build_kernel(bind_data(lower(fit; cache=nothing), data)).program
    u = [0.3]
    sampler = prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
    value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
    r = data.y .- (only(u) .+ (data.x .- 4))
    @test value ≈ -0.5 * ((1 + length(r))*log(2pi) + only(u)^2 + sum(abs2, r))
    @test only(grad) ≈ sum(r) - only(u)
    # A new method of the same function keeps the entry; the hit calls it.
    Core.eval(fit, :(offset_of(s) = 3s))
    @test offset(lower(fit)) == 6
    @test length(cache.entries) == 1
    # Another module's function of that name is another dependency.
    other = Module(gensym(:RKEmittedModels))
    Core.eval(other, :(offset_of(s) = s - 1))
    @test offset(lower(other)) == 1
    @test length(cache.entries) == 2
end

# A captured model takes the AST method's `frozen` and `cache` keywords and
# keeps its deferred scoped `merge` edits (snag `lower-rkppl-on-a-3649e4be`).
# Here a submodel states the group effects as their law, one scoped overlay
# on the calling model makes them non-centred, and a data-only definition is
# fitted from a fit-role copy of the covariate.
module LoweringCacheModels
using ReactiveKernelsPPL
fit_mean(v) = sum(v) / length(v)
@rkppl effects(g) = begin
    tau ~ LogNormal(0, 1)
    b[1:length(levels(g))] .~ Normal.(0, tau)
    return b
end
const law = RKPPLModel(quote
    x_mean = fit_mean(x_fit)
    a ~ Normal(0, 5)
    e ~ effects(grp)
    sigma ~ Exponential(1)
    mu = a .+ (x .- x_mean) .+ e[level]
    y .~ Normal.(mu, sigma)
end, @__MODULE__)
const overlay = quote
    e.z[1:length(levels(grp))] .~ Normal.(0, 1)
    e.b = e.z .* e.tau
end
end

@testset "a merged model lowers data-free with frozen and cache" begin
    M = LoweringCacheModels
    grp = ["a", "b", "b", "c", "a", "c"]
    level = [1, 2, 2, 3, 1, 3]
    x = [0.5, 1.5, 2.0, 3.5, 4.0, 5.5]
    train = Dict{Symbol,Any}(:x => x, :x_fit => x, :grp => grp, :level => level,
        :y => [0.3, -0.8, 1.1, 0.2, -0.4, 0.9])
    design = Dict{Symbol,Any}(:x => [1.0, 2.5, 0.0, 4.5, 3.0, 2.0], :grp => grp,
        :level => level, :y => [0.1, 0.6, -0.5, 1.4, 0.2, -0.3])
    coordinates(plan) = String.(collect(coordinate_names(build_kernel(plan).layout)))
    fit = bind_data(lower_rkppl(Base.merge(M.law, M.overlay), train; conditioned = (:y,)), train)
    state = frozen_values(fit, :x_mean)
    # The overlay's scoped edits hold: the model samples the innovations.
    @test any(startswith("e.z"), coordinates(fit)) && !any(startswith("e.b"), coordinates(fit))
    built = build_kernel(fit)
    reference = bind_data(fit, merge(design, Dict{Symbol,Any}(:x_fit => x)))
    u = [0.3 * sin(k) for k in 1:built.layout.total]
    value(plan) = Base.invokelatest(prepare_query(built, plan, :sampler), u)
    expected = value(reference)
    cache = LoweringCache()
    plans = map((nothing, cache, cache)) do c
        # A fresh merge each time, as a caller that rebuilds its target does.
        plan = lower_rkppl(Base.merge(M.law, M.overlay), design;
            conditioned = (:y,), frozen = state, cache = c)
        @test plan.frozen == state
        # Without `x_fit`, the fit's program and its value, through the record.
        @test value(bind_data(plan, design)) == expected
        plan
    end
    @test length(cache.entries) == 1
    # Each result owns its plan storage: the hit does not share the stored one.
    @test plans[3].assignments !== plans[2].assignments
    # The NamedTuple method takes the same keywords, `nothing` included.
    nt = (; design...)
    @test value(bind_data(lower_rkppl(Base.merge(M.law, M.overlay), nt;
        conditioned = (:y,), frozen = state, cache = nothing), design)) == expected
    @test lower_rkppl(Base.merge(M.law, M.overlay), nt; conditioned = (:y,),
        frozen = nothing, cache = nothing).frozen != state
    # The law without the overlay is another program: no hit on the merged one.
    centred = lower_rkppl(M.law, design; conditioned = (:y,), frozen = state, cache)
    @test length(cache.entries) == 2
    @test any(startswith("e.b"), coordinates(bind_data(centred, design)))
end

@testset "a downstream image replays a fitted lowering in a new Julia process" begin
    # A package directory lets the child use the active test environment and
    # its exact dependency versions, without a resolver or network access.
    fixture = joinpath(@__DIR__, "fixtures")
    load_path = join([fixture; Base.load_path()], Sys.iswindows() ? ';' : ':')
    probe = joinpath(fixture, "replay_lowering.jl")
    child = addenv(`$(Base.julia_cmd()) --startup-file=no --threads=2 $probe`, "JULIA_LOAD_PATH" => load_path)
    @test success(pipeline(child; stdout, stderr))
end
