using DifferentiationInterface, Distributions, Enzyme, Random, ReactiveKernels, ReactiveKernelsPPL, Test

_aps_add(x, y) = x + y
_aps_never_call(x, y) = error("shape discovery must not evaluate the cell")
_aps_nodes(x) = 0
_aps_nodes(x::Expr) = 1 + sum(_aps_nodes, x.args; init = 0)
_aps_nodes(x::ReactiveKernels._PlateProgram) = _aps_nodes(x.ast)
_aps_loops(x) = 0
_aps_loops(x::Expr) = (x.head in (:for, :while)) + sum(_aps_loops, x.args; init = 0)
_aps_loops(x::ReactiveKernels._PlateProgram) = _aps_loops(x.ast)

const _APS_HELPER = quote
    a ~ Normal(0, 1)
    mu = a .+ x
    @plate for i in eachindex(x)
        eta[i] = _aps_add(mu[i], 0.0 * x[i])
    end
    y .~ BernoulliLogit.(eta)
end

@testset "absent responses retain collected scalar plate extents" begin
    emitted_sizes = Dict{Int,Tuple{Int,Int,Int}}()
    for n in (0, 1, 2, 5), asdict in (false, true)
        data = (; x = collect(1.0:n))
        supplied = merge(data, (; y = zeros(Int, n)))
        container(d) = asdict ? Dict{Symbol,Any}(pairs(d)) : d
        plan = bind_data(lower_rkppl(_APS_HELPER, container(data);
            conditioned = (:y,), mod = @__MODULE__), container(data))
        fit = bind_data(lower_rkppl(_APS_HELPER, container(supplied);
            conditioned = (:y,), mod = @__MODULE__), container(supplied))
        built, fitbuilt = build_kernel(plan), build_kernel(fit)
        @test predictive_targets(built, plan).y.dims == (n,)
        pred, fitted = prepare_predictive(built, plan), prepare_predictive(fitbuilt, fit)
        if n in (2, 5) && !asdict
            emitted = ReactiveKernels.code_expr(pred.kernel)
            emitted_sizes[n] = (_aps_nodes(kernel_expr(plan, assign_layout(plan))),
                _aps_nodes(emitted), _aps_loops(emitted))
            @test _aps_loops(emitted) > 0
        end
        for a in (-0.7, 0.3)
            laws = predictive_laws(pred, [a]).y
            @test size(laws) == (n,)
            @test [p.p for p in laws] ≈ [1 / (1 + exp(-(a + x))) for x in data.x]
            @test Base.invokelatest(pred, [a], Xoshiro(17)) ==
                Base.invokelatest(fitted, [a], Xoshiro(17))
        end
        # Rebinding a fitted program must recover each new design's extent.
        rebound = bind_data(fit, container(data))
        @test predictive_targets(fitbuilt, rebound).y.dims == (n,)
        @test data.x == collect(1.0:n)
        if n == 5 && !asdict
            sampler = prepare_sampler(fitbuilt, fit, [0.3];
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
            value, gradient = sampler_value_and_gradient!(sampler, zeros(1), [0.3])
            probabilities = [1 / (1 + exp(-(0.3 + x))) for x in data.x]
            @test value ≈ logpdf(Normal(), 0.3) + sum(log1p.(-probabilities))
            @test only(gradient) ≈ -0.3 - sum(probabilities)
        end
    end
    # Data lengths change storage and runtime iteration, not emitted bodies.
    @test emitted_sizes[2] == emitted_sizes[5]
end

@testset "plate shape discovery does not evaluate user cells" begin
    source = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(x)
            eta[i] = _aps_never_call(a, x[i])
        end
        y .~ BernoulliLogit.(eta)
    end
    data = (; x = zeros(5))
    plan = bind_data(lower_rkppl(source, data; conditioned = (:y,),
        mod = @__MODULE__), data)
    @test size(plan.columns[:y]) == (5,)
    matrix_source = quote
        a ~ Normal(0, 1)
        @plate for i in axes(x, 1)
            eta[i] = _aps_never_call(a, x[i, 1])
        end
        y .~ BernoulliLogit.(eta)
    end
    for n in (0, 2, 5)
        data = (; x = zeros(n, 3))
        plan = bind_data(lower_rkppl(matrix_source, data; conditioned = (:y,),
            mod = @__MODULE__), data)
        @test size(plan.columns[:y]) == (n,)
    end
end

@testset "computed plate iterators beside ragged responses" begin
    source = quote
        a ~ Normal(0, 1)
        b[axes(G, 2)] .~ Normal.(0, 1)
        mu = a .+ G * b
        @plate for i in eachindex(mu)
            eta[i] = _aps_add(mu[i], 0.1)
        end
        @plate for i in eachindex(eta)
            logits[i] = _aps_add(eta[i], -0.1)
        end
        flag .~ BernoulliLogit.(logits)
        @plate for i in eachindex(times)
            y[i] .~ Normal.(logits[i] .+ times[i], 1.0)
        end
    end
    for n in (1, 2, 5)
        data = (; G = hcat(ones(n), collect(1.0:n)),
            times = [collect(1.0:mod(i, 3)) for i in 1:n])
        supplied = merge(data, (; flag = zeros(Int, n), y = zero.(data.times)))
        fit = bind_data(lower_rkppl(source, supplied;
            conditioned = (:flag, :y), mod = @__MODULE__), supplied)
        built = build_kernel(fit)
        absent = bind_data(fit, data)
        @test predictive_targets(built, absent).flag.dims == (n,)
        pred, fitted = prepare_predictive(built, absent), prepare_predictive(built, fit)
        u = unconstrain(built.layout, (; a = 0.3, b = [0.2, -0.1]))
        laws = predictive_laws(pred, u)
        expected = 0.3 .+ data.G * [0.2, -0.1]
        @test [law.p for law in laws.flag] ≈ 1 ./ (1 .+ exp.(-expected))
        @test length.(laws.y) == length.(data.times)
        @test all([mean(law) for law in laws.y[i]] ≈ expected[i] .+ data.times[i]
            for i in 1:n)
        @test Base.invokelatest(pred, u, Xoshiro(27)) ==
            Base.invokelatest(fitted, u, Xoshiro(27))
    end
end

function _aps_gather_source(domain; reduce = false)
    loc = reduce ? :(a + sum(times[rows[i]])) : :(a .+ times[rows[i]])
    quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(subject)
            mu[i] = $loc
        end
        @plate for i in eachindex($domain)
            y[i] .~ Normal.(mu[i], 0.1)
        end
    end
end

@testset "first predictive binding with a computed array location" begin
    programs = Dict{Int,Tuple{Int,Int}}()
    times = [0.2, 0.4, 0.6]
    designs = ([[1, 2], [3]], [Int[], [2, 1], [3], [1, 3, 2]], Vector{Int}[])
    for domain in (:y, :subject), rows in designs
        data = (; subject = collect(eachindex(rows)), times, rows)
        source = _aps_gather_source(domain)
        base = lower_rkppl(source, data; conditioned = (:y,), mod = @__MODULE__)
        plan = bind_data(base, data)
        built = build_kernel(plan)
        target = predictive_targets(built, plan).y
        @test target.kind === :cells && target.dims === nothing
        q = prepare_predictive(built, plan)
        fitdata = (; data..., y = [times[row] for row in rows])
        fit = bind_data(base, fitdata)
        qfit = prepare_predictive(built, fit)
        for a in (-0.3, 1.0)
            rng = Xoshiro(17)
            expected = [[rand(rng, Normal(a + times[j], 0.1)) for j in row] for row in rows]
            @test q([a], Xoshiro(17)).y == expected == qfit([a], Xoshiro(17)).y
        end
        if domain === :y && !isempty(rows)
            emitted = ReactiveKernels.code_expr(q.kernel)
            programs[length(rows)] = (_aps_nodes(emitted), _aps_loops(emitted))
            @test _aps_loops(emitted) > 0
        end
        if domain === :y && length(rows) == 2
            @test_throws ContractValidationError prepare_query(built, plan, :likelihood)
            sampler = prepare_sampler(built, fit, [0.3];
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
            val, grad = sampler_value_and_gradient!(sampler, zeros(1), [0.3])
            @test val ≈ logpdf(Normal(), 0.3) + sum(logpdf(Normal(0.3 + x, 0.1), x)
                for xs in fitdata.y for x in xs)
            @test only(grad) ≈ -0.3 - 0.3 * sum(length, rows) / 0.1^2
        end
    end
    @test programs[2] == programs[4]

    data = (; subject = [1, 2], times, rows = [[1, 2], [3]])
    source = _aps_gather_source(:subject; reduce = true)
    plan = bind_data(lower_rkppl(source, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(plan)
    @test predictive_targets(built, plan).y.kind === :array
    rng = Xoshiro(17)
    @test prepare_predictive(built, plan)([1.0], Xoshiro(17)).y ==
        [rand(rng, Normal(1 + sum(times[row]), 0.1)) for row in data.rows]
end

@testset "computed matrix locations broadcast with per-index vector scales" begin
    source = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(subject)
            mu[i] = a .+ times[rows[i]]
        end
        @plate for i in eachindex(y)
            y[i] .~ Normal.(mu[i], sigma[i])
        end
    end
    data = (; subject = [1, 2], times = [0.2, 0.4, 0.6],
        rows = [[1 2; 2 3], reshape([3, 1], 1, 2)], sigma = [[0.1, 0.2], [0.3]])
    base = lower_rkppl(source, data; conditioned = (:y,), mod = @__MODULE__)
    plan = bind_data(base, data)
    @test eltype(plan.columns[:y]) <: AbstractMatrix
    built = build_kernel(plan)
    fit = bind_data(base, (; data..., y = [data.times[r] for r in data.rows]))
    rng = Xoshiro(17)
    expected = [rand.(Ref(rng), Normal.(0.3 .+ data.times[r], sd))
        for (r, sd) in zip(data.rows, data.sigma)]
    for bound in (plan, fit)
        @test prepare_predictive(built, bound)([0.3], Xoshiro(17)).y == expected
    end
end

# A cell-local location and scale (snag rkppl-predictive-e113b71c, Bruno's
# QT cell): the surface collects each per-index law argument into a private
# plate, so the first binding of an absent response reads its cell rank off
# those plates, whatever the location's name. A helper the binding cannot
# see through still needs the declared rank, and its laws say so instead of
# leaving the predictive node with an array per argument.
_aps_conc(a, dt) = exp.(-a .* cumsum(dt))
_aps_hidden(a, dt) = Base.inferencebarrier(exp.(-a .* cumsum(dt)))
_aps_ports(plan) = ReactiveKernelsPPL._query_columns(plan)
_aps_data(plan) = Tuple(plan.columns[k] for k in _aps_ports(plan))
_aps_cell_local(loc, scale) = quote
    a ~ Normal(0, 1); nu ~ Gamma(4.0, 1.0); s ~ Exponential(1)
    @plate for i in eachindex(subject)
        conc = _aps_conc(a, dt[i])
        ecg_conc[i] = conc[ecg_rows[i]]
        loc = $loc
        y[i] .~ StudentT.(nu, loc, $scale)
        pk_loc[i] = conc[pk_rows[i]]
        pk[i] .~ Normal.(pk_loc[i], 0.1)
    end
end

@testset "first predictive binding with a cell-local location" begin
    data = (; subject = [1, 2, 3], dt = [[0.5, 1.0, 2.0], [1.0, 1.0], [3.0]],
        k = [[1.0, 2.0, 1.0], [1.0, 4.0], [2.0]], ecg_rows = [[1, 2, 3], [1, 2], [1]],
        pk_rows = [[1, 3], [2], [1]], pk = [[0.9, 0.5], [0.4], [0.2]])
    U = [0.3 0.4 0.2; 0.2 0.3 0.1; -0.1 0.0 -0.2]
    models = (
        # Bruno's QT cell: the scale reads an array per index.
        (:(1.0 .+ 0.1 .* ecg_conc[i]), :(s ./ sqrt.(k[i])), true),
        # Only the location, a cell local, holds an array per index.
        (:(1.0 .+ 0.1 .* conc[ecg_rows[i]]), :s, false),
    )
    for (loc, scale, per_index_scale) in models
        base = lower_rkppl(_aps_cell_local(loc, scale), data;
            conditioned = (:y, :pk), mod = @__MODULE__)
        plan = bind_data(base, data)
        declared = bind_data(base, data; response_cell_ranks = (y = 1,))
        built, dbuilt = build_kernel(plan), build_kernel(declared)
        targets = predictive_targets(built, plan)
        @test targets.y.kind === :cells && targets.y.dims === nothing
        q, qd = prepare_predictive(built, plan), prepare_predictive(dbuilt, declared)
        for j in axes(U, 2)
            u = U[:, j]
            c = constrain(built.layout, u)
            laws = predictive_laws(q, u).y
            @test length.(laws) == length.(data.ecg_rows)
            for i in eachindex(data.subject), e in eachindex(data.ecg_rows[i])
                l = laws[i][e]
                conc = _aps_conc(c.a, data.dt[i])
                @test l.μ ≈ 1.0 + 0.1 * conc[data.ecg_rows[i][e]]
                @test l.σ ≈ (per_index_scale ? c.s / sqrt(data.k[i][e]) : c.s)
                @test l.ρ.ν ≈ c.nu
            end
            @test q(u, Xoshiro(17)) == qd(u, Xoshiro(17))
        end
        # The node is numeric, so a cut vectorized over draws stacks it.
        cut = Base.invokelatest(ReactiveKernels.prepare, built.spec;
            have = (:unconstrained, _aps_ports(plan)...), want = predictive_node(built))
        reader = Base.invokelatest(ReactiveKernels.vectorize, cut;
            batched = :unconstrained, reuse = true,
            schedule = ReactiveKernels.NativeScheduling(; chunk_size = 2))
        value = Base.invokelatest(reader, U, _aps_data(plan)...)
        for j in axes(U, 2)
            @test predictive_draws(value, targets, Xoshiro(j); position = j) ==
                q(U[:, j], Xoshiro(j))
        end
    end

    # A reduction of the same cell local is one number per index.
    reduced = lower_rkppl(_aps_cell_local(:(1.0 + 0.1 * sum(conc[ecg_rows[i]])), :s),
        data; conditioned = (:y, :pk), mod = @__MODULE__)
    rplan = bind_data(reduced, data)
    rbuilt = build_kernel(rplan)
    @test predictive_targets(rbuilt, rplan).y.kind === :array
    u = U[:, 1]
    c = constrain(rbuilt.layout, u)
    laws = predictive_laws(prepare_predictive(rbuilt, rplan), u).y
    @test size(laws) == (3,)
    @test [l.μ for l in laws] ≈ [1.0 + 0.1 * sum(_aps_conc(c.a, data.dt[i])[data.ecg_rows[i]])
        for i in 1:3]

    # A helper the binding cannot see through hides the rank: the laws name
    # the declaration, which then draws what the visible helper does.
    hidden = lower_rkppl(_aps_cell_local(:(1.0 .+ 0.1 .* _aps_hidden(a, dt[i])[ecg_rows[i]]), :s),
        data; conditioned = (:y, :pk), mod = @__MODULE__)
    hplan = bind_data(hidden, data)
    hbuilt = build_kernel(hplan)
    @test predictive_targets(hbuilt, hplan).y.kind === :array
    err = try
        prepare_predictive(hbuilt, hplan)(u, Xoshiro(17))
        nothing
    catch e
        e
    end
    @test err isa ContractValidationError
    @test occursin("response_cell_ranks = (y = 1,)", sprint(showerror, err))
    cut = Base.invokelatest(ReactiveKernels.prepare, hbuilt.spec;
        have = (:unconstrained, _aps_ports(hplan)...), want = predictive_node(hbuilt))
    @test_throws ContractValidationError Base.invokelatest(cut, u, _aps_data(hplan)...)
    hdeclared = bind_data(hidden, data; response_cell_ranks = (y = 1,))
    visible = bind_data(lower_rkppl(_aps_cell_local(:(1.0 .+ 0.1 .* conc[ecg_rows[i]]), :s),
        data; conditioned = (:y, :pk), mod = @__MODULE__), data)
    @test prepare_predictive(build_kernel(hdeclared), hdeclared)(u, Xoshiro(17)) ==
        prepare_predictive(build_kernel(visible), visible)(u, Xoshiro(17))
end

# A caller-owned law observed in a dotted cell (`y[i] .~ LogDensity.(f, …)`)
# holds one array per index as a family's cell does (snag
# rkppl-response-c-db276459: BRM's kernel cell observed through
# `_rk_observation_source!`). Its omitted observation takes its cell rank
# from a declaration, from the binding being rebound, or from the law
# arguments the cell computes per index, and binds on the fit's graph.
ReactiveKernels.@kernel _aps_shifted(value, location, reference, scale) = begin
    r = ((value - location) + reference) / scale
    logdensity = (-0.5 * log(2pi) - log(scale)) - 0.5 * r * r
    return logdensity
end
ReactiveKernels.@kernel _aps_reader(xs, a) = begin
    cells = ReactiveKernels.plate(xs) do x
        x .* a
    end
    return cells
end
_aps_law_cell(cell...) = quote
    a ~ Normal(0, 0.7)
    sigma ~ Exponential(0.9)
    @plate for i in eachindex(x)
        loc = x[i] .* a
        $(cell...)
        locs[i] = loc
    end
end

@testset "an omitted caller-owned law's dotted cell binds its cells" begin
    train0 = (; x = [[0.2, 0.5], [0.1], [0.7, -0.3, 0.4]],
        reference = [[0.1, 0.4], [0.0], [-0.2, 0.3, 0.1]],
        y = [[0.1, 0.4], [-0.1], [-0.2, 0.2, 0.5]])
    design0 = (; x = [[0.3, 0.6, 0.9], [0.2], Float64[]],
        reference = [[0.0, 0.1, 0.2], [0.3], Float64[]])
    u = [0.3, log(0.8)]
    a = u[1]
    computed_cell(law) = _aps_law_cell(:(retained = reference[i] .* (1 + a)), law)
    computed = (computed_cell(:(y[i] .~ LogDensity.(_aps_shifted, loc, retained, sigma))),
        computed_cell(:(y[i] .~ Normal.(loc .- retained, sigma))))
    # A reader's cells as the law argument.
    reader_cell(law) = quote
        a ~ Normal(0, 0.7)
        sigma ~ Exponential(0.9)
        locs = _aps_reader(x, a)
        @plate for i in eachindex(x)
            $law
        end
    end
    reader = (reader_cell(:(y[i] .~ LogDensity.(_aps_shifted, locs[i], 0.0, sigma))),
        reader_cell(:(y[i] .~ Normal.(locs[i], sigma))))
    # Direct per-index arguments may themselves lower to collected plates.
    # Compare against the equivalent family rather than assuming that the
    # absent stand-in carries the law's eventual runtime cell dimensions.
    direct = (_aps_law_cell(:(y[i] .~ LogDensity.(_aps_shifted, x[i] .* a, reference[i], sigma))),
        _aps_law_cell(:(y[i] .~ Normal.(x[i] .* a .- reference[i], sigma))))
    @testset "$label" for (label, (source, family)) in
            ((:computed, computed), (:reader, reader), (:direct, direct))
        # The reader's model reads no reference values.
        train, design = label === :reader ?
            (Base.structdiff(train0, (; reference = 0)), Base.structdiff(design0, (; reference = 0))) :
            (train0, design0)
        base = lower_rkppl(source, train; conditioned = (:y,), mod = @__MODULE__)
        fit = bind_data(base, train)
        built = build_kernel(fit)
        @test fit.columns[:y] == train.y
        unbound = lower_rkppl(source, design; conditioned = (:y,), mod = @__MODULE__)
        family_unbound = lower_rkppl(family, design; conditioned = (:y,), mod = @__MODULE__)
        # Declare the control's known vector rank: a family may not infer
        # a helper's array result when its location is an identity read.
        # All three caller-law routes below must establish that rank.
        control = bind_data(family_unbound, design; response_cell_ranks = (y = 1,))
        for bound in (bind_data(unbound, design; response_cell_ranks = Dict(:y => 1)),
                bind_data(unbound, design), bind_data(fit, design))
            y = bound.columns[:y]
            @test y isa ReactiveKernelsPPL._AbsentCells{Vector{Float64}}
            @test length(y) == length(design.x)
            @test typeof(y) === typeof(control.columns[:y])
            @test size.(y) == size.(control.columns[:y])
            # The fit's graph declares one vector per index for `y` and
            # accepts the stand-in: its cell values evaluate on the design.
            cut = Base.invokelatest(ReactiveKernels.prepare, built.spec;
                have = (:unconstrained, _aps_ports(bound)...), want = :locs)
            @test Base.invokelatest(cut, u, _aps_data(bound)...) ≈ design.x .* a
        end
        padded = bind_data(unbound, design; response_cell_ranks = (y = 2,))
        family_padded = bind_data(family_unbound, design; response_cell_ranks = (y = 2,))
        @test padded.columns[:y] isa ReactiveKernelsPPL._AbsentCells{Matrix{Float64}}
        @test size.(padded.columns[:y]) == size.(family_padded.columns[:y])
        @test_throws "rank-2 array" bind_data(base, train; response_cell_ranks = (y = 2,))
        @test_throws "dotted plate" bind_data(unbound, design; response_cell_ranks = (locs = 1,))
    end
    # An undotted caller-owned observation is no cell: it declares no rank.
    whole = quote
        a ~ Normal(0, 1)
        y .~ LogDensity.(_aps_shifted, a, 0.0, 1.0)
    end
    @test_throws "dotted plate" bind_data(lower_rkppl(whole, (; y = [0.1, 0.2]);
        conditioned = (:y,), mod = @__MODULE__), (; y = [0.1, 0.2]);
        response_cell_ranks = (y = 1,))
end

# An observation may sit in a plate of its own over `eachindex(y)` and read
# per index values another plate wrote, as BRM emits a kernel cell's law
# arguments (snag rkppl-caller-law-f0096ff4). The omitted `y` cannot size
# that plate, so it takes the indices of the values it gathers at its own
# index, for a caller-owned law and a family alike, whether the cell reads
# them as they are or composes them.
_aps_two_plates(law) = quote
    a ~ Normal(0, 0.7)
    sigma ~ Exponential(0.9)
    @plate for i in eachindex(x)
        loc = x[i] .* a
        retained = reference[i] .* (1 + a)
        locs[i] = loc
        arg1[i] = loc
        arg2[i] = retained
        diff[i] = loc .- retained
    end
    @plate for i in eachindex(y)
        $law
    end
end

@testset "an omitted observation in a plate over its own indices counts the cells it reads" begin
    train = (; x = [[0.2, 0.5], [0.1], [0.7, -0.3, 0.4]],
        reference = [[0.1, 0.4], [0.0], [-0.2, 0.3, 0.1]],
        y = [[0.1, 0.4], [-0.1], [-0.2, 0.2, 0.5]])
    # The control reads one value another plate wrote, which was sized
    # before this snag.
    control_source = _aps_two_plates(:(y[i] .~ Normal.(diff[i], sigma)))
    sources = (
        caller = _aps_two_plates(:(y[i] .~ LogDensity.(_aps_shifted, arg1[i], arg2[i], sigma))),
        caller_composed = _aps_two_plates(
            :(y[i] .~ LogDensity.(_aps_shifted, arg1[i] .+ 0.0, arg2[i], sigma))),
        # Bound data the cell gathers at its index counts too.
        caller_data = _aps_two_plates(
            :(y[i] .~ LogDensity.(_aps_shifted, x[i] .* a, reference[i], sigma))),
        family_composed = _aps_two_plates(:(y[i] .~ Normal.(arg1[i] .- arg2[i], sigma))))
    u = [0.3, log(0.8)]
    designs = ((; x = [[0.3, 0.6, 0.9]], reference = [[0.0, 0.1, 0.2]]),
        (; x = [[0.3, 0.6, 0.9], [0.2]], reference = [[0.0, 0.1, 0.2], [0.3]]),
        (; x = [[0.3, 0.6], Float64[], [0.5, 0.1, 0.4, 0.2], [0.7]],
            reference = [[0.0, 0.1], Float64[], [0.1, 0.2, 0.3, 0.4], [0.5]]))
    @testset "$label" for (label, source) in pairs(sources)
        fit = bind_data(lower_rkppl(source, train; conditioned = (:y,), mod = @__MODULE__), train)
        built = build_kernel(fit)
        for design in designs
            unbound = lower_rkppl(source, design; conditioned = (:y,), mod = @__MODULE__)
            control = bind_data(lower_rkppl(control_source, design; conditioned = (:y,),
                mod = @__MODULE__), design; response_cell_ranks = (y = 1,))
            @test length(control.columns[:y]) == length(design.x)
            for bound in (bind_data(unbound, design), bind_data(fit, design))
                y = bound.columns[:y]
                @test y isa ReactiveKernelsPPL._AbsentCells{Vector{Float64}}
                @test length(y) == length(design.x)
                # Data read at the index gives each cell its extent; a value
                # the graph computes leaves a one-entry cell of its rank, as
                # the control's.
                @test size.(y) == (label === :caller_data ? size.(design.x) :
                    size.(control.columns[:y]))
                cut = Base.invokelatest(ReactiveKernels.prepare, built.spec;
                    have = (:unconstrained, _aps_ports(bound)...), want = :locs)
                @test Base.invokelatest(cut, u, _aps_data(bound)...) ≈ design.x .* u[1]
            end
        end
    end
    # Values gathered at the plate's index with different numbers of
    # indices leave the omitted response's indices undetermined. This is the
    # rule the operands of a family's or a caller-owned law's absent response
    # already follow (`_size_absent_responses!`'s broadcast-shape refusals),
    # applied to a plate over the response's own indices.
    mismatched = _aps_two_plates(:(y[i] .~ Normal.(arg1[i] .+ z[i], sigma)))
    design = (; x = [[0.3], [0.2]], reference = [[0.0], [0.3]], z = [0.1, 0.2, 0.3])
    @test_throws "reads per index" bind_data(lower_rkppl(mismatched, design;
        conditioned = (:y,), mod = @__MODULE__), design)
end
