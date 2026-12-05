using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test

# A dotted `@plate` cell broadcasts over its own iteration's values, as the
# Julia loop it states does. A response holding one array per index (ragged,
# possibly empty) is observed entry by entry inside a retained group plate.

ReactiveKernels.@kernel _cba_reader(t, dose, log_k) = begin
    cells = ReactiveKernels.plate(t, dose) do ti, di
        di .* exp.(-exp(log_k) .* ti)
    end
    return cells
end

# A visible scalar law, an ordinary Julia law and a data-only grouping helper
# for the sampling-RHS and derived-response cells.
ReactiveKernels.@kernel _cba_score(value, mu, sigma) = begin
    r = (value - mu) / sigma
    return -0.5 * log(2pi) - log(sigma) - 0.5 * r * r
end
_cba_normal_lpdf(value, mu, sigma) = -0.5 * log(2pi) - log(sigma) - 0.5 * ((value - mu) / sigma)^2
# The same law reached through a module path, a law that takes a constant
# object among its arguments, and a module function whose name a model
# definition reuses.
module CellBroadcastLaws
normal_lpdf(value, mu, sigma) = -0.5 * log(2pi) - log(sigma) - 0.5 * ((value - mu) / sigma)^2
end
struct _CbaShift
    by::Float64
end
const _CBA_SHIFT = _CbaShift(0.125)
_cba_shifted_lpdf(value, shift::_CbaShift, mu, sigma) =
    _cba_normal_lpdf(value, mu + shift.by, sigma)
_cba_shadowed(value) = value
_cba_gather(raw, rows) = [raw[r] for r in rows]
_cba_reader_value(d, q, i) = d.dose[i] .* exp.(-exp(q.a) .* d.x[i])

function _cba_data(sizes)
    n = length(sizes)
    x = [Float64[0.1 * i + 0.3 * j for j in 1:k] for (i, k) in enumerate(sizes)]
    y = [0.3 .+ 0.5 .* sin.(3 .* xi .+ i) for (i, xi) in enumerate(x)]
    counts = [[mod(3i + j, 4) for j in 1:k] for (i, k) in enumerate(sizes)]
    bin = [[mod(i + 2j, 3) == 0 ? 1 : 0 for j in 1:k] for (i, k) in enumerate(sizes)]
    w = [Float64[0.5 + 0.25 * j for j in 1:k] for k in sizes]
    dose = collect(range(1.0, 2.0; length = n))
    mu = collect(range(-0.3, 0.4; length = n))
    # `y` flattened, and the rows of each index in the flat vector.
    yraw = reduce(vcat, y; init = Float64[])
    rows = [collect(sum(sizes[1:i-1]; init = 0) .+ (1:k)) for (i, k) in enumerate(sizes)]
    return (; x, y, counts, bin, w, dose, mu, yraw, rows)
end

_cba_response(kind) = kind in (:poisson, :poisson_reader, :nb2_scaled) ? :counts :
    kind === :bernoulli_reader ? :bin : kind === :derived ? :yd : :y

# The observation cell and its per-entry oracle for each kind; parameters
# `a`, `b`, `sigma` are declared in every program.
function _cba_case(kind)
    kind === :reader && return (
        :(loc = _cba_reader(x, dose, a)),
        :(y[i] .~ Normal.(loc[i], sigma)),
        (d, q, i) -> logpdf.(Normal.(d.dose[i] .* exp.(-exp(q.a) .* d.x[i]), q.sigma), d.y[i]))
    kind === :data && return (nothing,
        :(y[i] .~ Normal.(x[i], sigma)),
        (d, q, i) -> logpdf.(Normal.(d.x[i], q.sigma), d.y[i]))
    kind === :computed && return (nothing,
        :(y[i] .~ Normal.(a .+ b .* x[i], sigma)),
        (d, q, i) -> logpdf.(Normal.(q.a .+ q.b .* d.x[i], q.sigma), d.y[i]))
    kind === :local && return (nothing,
        Expr(:block, :(m = a .+ b .* x[i]), :(y[i] .~ Normal.(m, sigma))),
        (d, q, i) -> logpdf.(Normal.(q.a .+ q.b .* d.x[i], q.sigma), d.y[i]))
    kind === :group_scalar && return (nothing,
        :(y[i] .~ Normal.(mu[i] + a, sigma)),
        (d, q, i) -> logpdf.(Normal(d.mu[i] + q.a, q.sigma), d.y[i]))
    kind === :shared && return (nothing,
        :(y[i] .~ Normal.(a, sigma)),
        (d, q, i) -> logpdf.(Normal(q.a, q.sigma), d.y[i]))
    kind === :poisson && return (nothing,
        :(counts[i] .~ Poisson.(exp.(a .+ b .* x[i]))),
        (d, q, i) -> logpdf.(Poisson.(exp.(q.a .+ q.b .* d.x[i])), d.counts[i]))
    kind === :weighted && return (nothing,
        :(y[i] .~ weighted.(Normal.(a .+ x[i], sigma), w[i])),
        (d, q, i) -> d.w[i] .* logpdf.(Normal.(q.a .+ d.x[i], q.sigma), d.y[i]))
    kind === :censored && return (nothing,
        :(y[i] .~ censored.(Normal.(a .+ b .* x[i], sigma), -0.1, 0.7)),
        (d, q, i) -> logpdf.(censored.(Normal.(q.a .+ q.b .* d.x[i], q.sigma), -0.1, 0.7),
            clamp.(d.y[i], -0.1, 0.7)))
    # A visible KernelSpec law and an ordinary Julia law (rkppl-use §2).
    kind === :sampling_kernel && return (
        :(loc = _cba_reader(x, dose, a)),
        :(y[i] .~ LogDensity.(_cba_score, loc[i], sigma)),
        (d, q, i) -> logpdf.(Normal.(_cba_reader_value(d, q, i), q.sigma), d.y[i]))
    kind === :sampling_function && return (nothing,
        :(y[i] .~ LogDensity.(_cba_normal_lpdf, a .+ b .* x[i], sigma)),
        (d, q, i) -> logpdf.(Normal.(q.a .+ q.b .* d.x[i], q.sigma), d.y[i]))
    # The law and its arguments may name module bindings: each is one object
    # for every index, not a value per index. A model name shadows a module
    # function of the same name and stays a model value.
    kind === :sampling_path && return (nothing,
        :(y[i] .~ LogDensity.(CellBroadcastLaws.normal_lpdf, a .+ b .* x[i], sigma)),
        (d, q, i) -> logpdf.(Normal.(q.a .+ q.b .* d.x[i], q.sigma), d.y[i]))
    kind === :sampling_constant && return (nothing,
        :(y[i] .~ LogDensity.(_cba_shifted_lpdf, _CBA_SHIFT, a .+ b .* x[i], sigma)),
        (d, q, i) -> logpdf.(Normal.(q.a .+ q.b .* d.x[i] .+ 0.125, q.sigma), d.y[i]))
    kind === :shadowed && return (
        :(_cba_shadowed = a + b),
        :(y[i] .~ Normal.(_cba_shadowed, sigma)),
        (d, q, i) -> logpdf.(Normal(q.a + q.b, q.sigma), d.y[i]))
    # Link families located by a composed reader's cells.
    kind === :bernoulli_reader && return (
        :(eta = _cba_reader(x, dose, a)),
        :(bin[i] .~ BernoulliLogit.(eta[i])),
        (d, q, i) -> logpdf.(Bernoulli.(1 ./ (1 .+ exp.(-_cba_reader_value(d, q, i)))), d.bin[i]))
    kind === :poisson_reader && return (
        :(eta = _cba_reader(x, dose, a)),
        :(counts[i] .~ Poisson.(exp.(eta[i]))),
        (d, q, i) -> logpdf.(Poisson.(exp.(_cba_reader_value(d, q, i))), d.counts[i]))
    # Per-index scalar arithmetic and per-index array scales.
    kind === :scaled && return (nothing,
        :(y[i] .~ Normal.(a .+ b .* x[i], dose[i] * sigma)),
        (d, q, i) -> logpdf.(Normal.(q.a .+ q.b .* d.x[i], d.dose[i] * q.sigma), d.y[i]))
    kind === :scaled_named && return (
        :(sc = dose .* sigma),
        :(y[i] .~ Normal.(a .+ b .* x[i], sc[i])),
        (d, q, i) -> logpdf.(Normal.(q.a .+ q.b .* d.x[i], d.dose[i] * q.sigma), d.y[i]))
    kind === :array_scale && return (nothing,
        :(y[i] .~ Normal.(a, sigma .* exp.(b .* x[i]))),
        (d, q, i) -> logpdf.(Normal.(q.a, q.sigma .* exp.(q.b .* d.x[i])), d.y[i]))
    kind === :nb2_scaled && return (nothing,
        :(counts[i] .~ NegativeBinomial2.(exp.(a .+ b .* x[i]), dose[i] * sigma)),
        function (d, q, i)
            m, phi = exp.(q.a .+ q.b .* d.x[i]), d.dose[i] * q.sigma
            logpdf.(NegativeBinomial.(phi, phi ./ (phi .+ m)), d.counts[i])
        end)
    # A data-only definition holding one array per index as the response.
    kind === :derived && return (
        :(yd = _cba_gather(yraw, rows)),
        :(yd[i] .~ Normal.(a .+ b .* x[i], sigma)),
        (d, q, i) -> logpdf.(Normal.(q.a .+ q.b .* d.x[i], q.sigma), d.y[i]))
    error("unknown kind $kind")
end

function _cba_fixture(kind, sizes; unbound = nothing)
    d = _cba_data(sizes)
    kind === :censored && (d = merge(d, (; y = [clamp.(v, -0.1, 0.7) for v in d.y])))
    definition, cell, entry = _cba_case(kind)
    response = _cba_response(kind)
    ast = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        sigma ~ Exponential(1.0)
    end
    definition === nothing || push!(ast.args, definition)
    push!(ast.args, Expr(:macrocall, Symbol("@plate"), LineNumberNode(1),
        Expr(:for, :(i = eachindex($response)), cell isa Expr && cell.head === :block ?
            cell : Expr(:block, cell))))
    data = Dict(pairs(d))
    for r in (:y, :counts, :bin)
        r === response || delete!(data, r)
    end
    response === :yd || (delete!(data, :yraw); delete!(data, :rows))
    unbound === nothing &&
        (unbound = lower_rkppl(ast, data; conditioned = (response,), mod = @__MODULE__))
    bound = bind_data(unbound, data)
    built = build_kernel(bound)
    u = unconstrain(built.layout, (; a = 0.25, b = -0.3, sigma = 0.8))
    pointwise(v) = [entry(d, constrain(built.layout, v), i) for i in eachindex(sizes)]
    function oracle(v)
        q = constrain(built.layout, v)
        logpdf(Normal(), q.a) + logpdf(Normal(), q.b) + logpdf(Exponential(1.0), q.sigma) +
            logjac(built.layout, v) + sum(sum(pw; init = 0.0) for pw in pointwise(v); init = 0.0)
    end
    return (; kind, response, data, unbound, bound, built, u, oracle, pointwise)
end

function _cba_fd(f, u)
    h = cbrt(eps(Float64))
    [begin
        up, down = copy(u), copy(u)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / (2h)
    end for i in eachindex(u)]
end

_cba_structure(program) = [(e.kind, e.depth) for e in recipe_inventory(program)
    if e.kind !== :ordinary]

function _cba_check(kind, sizes)
    fx = _cba_fixture(kind, sizes)
    saved = deepcopy(fx.data)
    sampler = prepare_sampler(fx.built, fx.bound, fx.u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    for shift in (0.0, 0.07)
        u = fx.u .+ shift
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ fx.oracle(u) rtol = 1e-10
        @test gradient ≈ _cba_fd(fx.oracle, u) rtol = 1e-5 atol = 1e-7
        pw = Base.invokelatest(prepare_query(fx.built, fx.bound, :pointwise), u)
        expected = fx.pointwise(u)
        # The pointwise result keeps the response's shape: one array of
        # observation densities per index.
        @test length(pw[fx.response]) == length(sizes)
        @test all(length.(pw[fx.response]) .== collect(sizes))
        @test all(pw[fx.response] .≈ expected)
        lik = Base.invokelatest(prepare_query(fx.built, fx.bound, :likelihood), u)
        @test lik ≈ sum(sum(p; init = 0.0) for p in expected) rtol = 1e-10
    end
    @test isequal(fx.data, saved)
end

const _CBA_SIZES = ((3, 2, 0, 1), (0, 4, 1, 5, 2, 3, 0, 2))

@testset "dotted plate cells over one array per index: native values and gradients" begin
    for kind in (:reader, :data, :computed, :local, :group_scalar, :shared,
            :poisson, :weighted, :censored), sizes in _CBA_SIZES
        _cba_check(kind, sizes)
    end
end

# Each response family and sampling law of a flat observation runs on each
# index's entries: caller-owned laws (a visible kernel and an ordinary
# function), link families over a composed reader, per-index scalar and
# array arguments, and a data-only definition as the response.
@testset "dotted plate cells over arrays: sampling laws, links, per-index arguments, derived responses" begin
    for kind in (:sampling_kernel, :sampling_function, :sampling_path,
            :sampling_constant, :shadowed, :bernoulli_reader, :poisson_reader, :scaled,
            :scaled_named, :array_scale, :nb2_scaled, :derived),
            sizes in _CBA_SIZES
        _cba_check(kind, sizes)
    end
end

# The same observation over the flattened response and covariates is the
# flat equivalent: one density per entry, summed in the same order.
_cba_strip_index(ex) = ex isa Expr ? (Meta.isexpr(ex, :ref, 2) && ex.args[2] === :i ?
    ex.args[1] : Expr(ex.head, map(_cba_strip_index, ex.args)...)) : ex

@testset "dotted plate cells over arrays match the flat response" begin
    sizes = (3, 2, 0, 1)
    d = _cba_data(sizes)
    cat3 = [[1 + mod(i + j, 3) for j in 1:k] for (i, k) in enumerate(sizes)]
    trials = [[4 + j for j in 1:k] for k in sizes]
    nested = Dict{Symbol,Any}(:x => d.x, :y => d.y, :cat3 => cat3,
        :counts => d.counts, :trials => trials)
    flat = Dict{Symbol,Any}(k => reduce(vcat, v; init = eltype(eltype(v))[]) for (k, v) in nested)
    declarations = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        sigma ~ Exponential(1.0)
        c ~ Ordered(Normal(0, 1), 2)
        nu ~ Exponential(0.2)
    end
    function sampler(ast, data, response, u)
        data = Dict(k => v for (k, v) in data if k === response || k ∉ (:y, :cat3, :counts))
        bound = bind_data(lower_rkppl(ast, data; conditioned = (response,),
            mod = @__MODULE__), data)
        return prepare_sampler(build_kernel(bound), bound, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
    end
    u = 0.1 .+ 0.05 .* (1:6)
    for (response, cell) in (
            (:y, :(y[i] .~ StudentT.(1 + nu, a .+ b .* x[i], sigma))),
            (:y, :(y[i] .~ truncated.(Normal.(a .+ b .* x[i], sigma), -1.0, 1.0))),
            (:counts, :(counts[i] .~ Binomial.(trials[i], logistic.(a .+ b .* x[i])))),
            (:counts, :(counts[i] .~ ZeroInflatedPoisson.(exp.(a .+ b .* x[i]), logistic.(b)))),
            (:cat3, :(cat3[i] .~ OrderedLogistic.(a .+ b .* x[i], Ref(c)))),
            (:cat3, :(cat3[i] .~ Ordinal.(StoppingRatio(), LogitLink(), a .+ b .* x[i], Ref(c)))),
            (:cat3, :(cat3[i] .~ CategoricalLogit.(a .+ x[i], b .* x[i]))))
        cells = Expr(:block, declarations.args..., Expr(:macrocall, Symbol("@plate"),
            LineNumberNode(1), Expr(:for, :(i = eachindex($response)), Expr(:block, cell))))
        whole = Expr(:block, declarations.args..., _cba_strip_index(cell))
        g, gflat = similar(u), similar(u)
        value, _ = sampler_value_and_gradient!(sampler(cells, nested, response, u), g, u)
        expected, _ = sampler_value_and_gradient!(sampler(whole, flat, response, u), gflat, u)
        @test value ≈ expected rtol = 1e-12
        @test g ≈ gflat rtol = 1e-9 atol = 1e-12
    end
end

@testset "dotted plate cells over arrays retain a nested group plate" begin
    for kind in (:computed, :sampling_kernel, :bernoulli_reader, :scaled, :derived)
        small = _cba_fixture(kind, (3, 2, 0, 1))
        large = _cba_fixture(kind, (0, 4, 1, 5, 2, 3, 0, 2, 6, 1, 1, 3))
        # One observation plate per index, nested in the group plate (RK native
        # nested plates); the computed location is its own retained cell.
        @test (:plate, 1) in _cba_structure(small.built.spec)
        @test _cba_structure(small.built.spec) == _cba_structure(large.built.spec)
        query(fx) = prepare_query(fx.built, fx.bound, :likelihood)
        @test _cba_structure(query(small)) == _cba_structure(query(large))
        @test count(==((:plate, 1)), _cba_structure(query(small))) == 1
    end
end

@testset "dotted plate cells over arrays: empty domains and rebinding" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(a .+ x[i], sigma)
        end
    end
    law = @rkppl begin
        a ~ Normal(0, 1)
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(y)
            y[i] .~ LogDensity.(_cba_score, a .+ x[i], sigma)
        end
    end
    u = [0.2, log(0.8)]
    for model in (m, law), (x, y) in (([Float64[], Float64[]], [Float64[], Float64[]]),
            (Vector{Float64}[], Vector{Float64}[]))
        plan = model(; x) | (; y)
        built = build_kernel(plan)
        @test Base.invokelatest(prepare_query(built, plan, :likelihood), u) == 0.0
    end
    # A literal loop over every index observes each index's whole array.
    literal = @rkppl begin
        a ~ Normal(0, 1)
        sigma ~ Exponential(1.0)
        @plate for i in 1:4
            y[i] .~ Normal.(a .+ x[i], sigma)
        end
    end
    d = _cba_data((3, 2, 0, 1))
    plan = literal(; x = d.x) | (; y = d.y)
    built = build_kernel(plan)
    @test Base.invokelatest(prepare_query(built, plan, :likelihood), u) ≈
        sum(sum(logpdf.(Normal.(0.2 .+ d.x[i], 0.8), d.y[i]); init = 0.0) for i in 1:4)
    # A names-only plan binds arrays per index of any lengths.
    fx = _cba_fixture(:computed, (3, 2, 0, 1))
    other = _cba_fixture(:computed, (1, 0, 4); unbound = fx.unbound)
    lik = Base.invokelatest(prepare_query(other.built, other.bound, :likelihood), other.u)
    @test lik ≈ sum(sum(p; init = 0.0) for p in other.pointwise(other.u)) rtol = 1e-10
end

# The loop may iterate another array's indices (`eachindex(t)`, `axes(t, 1)`).
# That array supplies indices, not values: its arrays need not broadcast with
# the response's, here `t[i]` is longer than `y[i]` and a cell local selects
# `y[i]`'s entries from it.
_cba_pick(t, picks, rate) = t[picks] .* exp(rate)

@testset "dotted plate cells over arrays iterate another array's indices" begin
    sizes = (3, 2, 0, 1)
    d = _cba_data(sizes)
    t = [[0.2 .* xi; 0.9 + 0.1 * i; 1.1] for (i, xi) in enumerate(d.x)]
    picks = [collect(k + 1:-1:2) for k in sizes]
    data = Dict{Symbol,Any}(:t => t, :picks => picks, :x => d.x, :y => d.y)
    picked(q, i) = logpdf.(Normal.(_cba_pick(t[i], picks[i], q.a), q.sigma), d.y[i])
    cells = (
        # A cell local, an indexed output of it, and the inline call.
        (Expr(:block, :(m = _cba_pick(t[i], picks[i], a)), :(y[i] .~ Normal.(m, sigma))), picked),
        (Expr(:block, :(m = _cba_pick(t[i], picks[i], a)), :(c[i] = m),
            :(y[i] .~ Normal.(c[i], sigma))), picked),
        (:(y[i] .~ Normal.(_cba_pick(t[i], picks[i], a), sigma)), picked),
        # Data read per index still supplies that index's array.
        (:(y[i] .~ Normal.(a .+ b .* x[i], sigma)),
            (q, i) -> logpdf.(Normal.(q.a .+ q.b .* d.x[i], q.sigma), d.y[i])),
        (:(y[i] .~ Normal.(a, sigma)), (q, i) -> logpdf.(Normal(q.a, q.sigma), d.y[i])))
    declarations = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        sigma ~ Exponential(1.0)
    end
    program(iterator, cell) = Expr(:block, declarations.args...,
        Expr(:macrocall, Symbol("@plate"), LineNumberNode(1), Expr(:for, :(i = $iterator),
            Meta.isexpr(cell, :block) ? cell : Expr(:block, cell))))
    for iterator in (:(eachindex(t)), :(axes(t, 1)), :(eachindex(y))), (cell, entry) in cells
        saved = deepcopy(data)
        bound = bind_data(lower_rkppl(program(iterator, cell), data; conditioned = (:y,),
            mod = @__MODULE__), data)
        built = build_kernel(bound)
        function oracle(v)
            q = constrain(built.layout, v)
            logpdf(Normal(), q.a) + logpdf(Normal(), q.b) + logpdf(Exponential(1.0), q.sigma) +
                logjac(built.layout, v) +
                sum(sum(entry(q, i); init = 0.0) for i in eachindex(sizes); init = 0.0)
        end
        u = unconstrain(built.layout, (; a = 0.25, b = -0.3, sigma = 0.8))
        sampler = prepare_sampler(built, bound, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ oracle(u) rtol = 1e-10
        @test gradient ≈ _cba_fd(oracle, u) rtol = 1e-5 atol = 1e-7
        pw = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
        q = constrain(built.layout, u)
        @test length.(pw.y) == collect(sizes)
        @test all(pw.y .≈ [entry(q, i) for i in eachindex(sizes)])
        @test isequal(data, saved)
    end
    local_cell = program(:(eachindex(t)), first(first(cells)))
    bindwith(ast, data) = bind_data(lower_rkppl(ast, data; conditioned = (:y,),
        mod = @__MODULE__), data)
    # Refused: the loop indexes `y` outside its entries (Julia's BoundsError).
    @test_throws "indexes outside" bindwith(local_cell,
        merge(data, Dict(:t => [t; [[1.0]]], :picks => [picks; [Int[]]])))
    # USER 1stmpbw: the loop scores exactly its authored indices. The fourth
    # response cell is outside this loop, while its empty third cell remains.
    selected = merge(data, Dict(:t => t[1:3], :picks => picks[1:3]))
    saved = deepcopy(selected)
    bound = bindwith(local_cell, selected)
    built = build_kernel(bound)
    selected_entry = last(first(cells))
    selected_oracle(v) = let q = constrain(built.layout, v)
        logpdf(Normal(), q.a) + logpdf(Normal(), q.b) +
            logpdf(Exponential(1), q.sigma) + logjac(built.layout, v) +
            sum(sum(selected_entry(q, i); init = 0.0) for i in 1:3; init = 0.0)
    end
    u = unconstrain(built.layout, (; a = 0.25, b = -0.3, sigma = 0.8))
    sampler = prepare_sampler(built, bound, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ selected_oracle(u) rtol = 1e-10
    @test gradient ≈ _cba_fd(selected_oracle, u) rtol = 1e-5 atol = 1e-7
    pointwise = Base.invokelatest(prepare_query(built, bound, :pointwise), u).y
    q = constrain(built.layout, u)
    @test length.(pointwise) == collect(sizes[1:3])
    @test all(pointwise .≈ [selected_entry(q, i) for i in 1:3])
    @test isequal(selected, saved)
    # Reuse the same build with a longer, non-finite unselected tail. Only
    # the fourth response cell changes; the loop still selects indices 1:3.
    changed_tail = deepcopy(selected)
    changed_tail[:y][4] = [NaN, Inf, -Inf, 99.0]
    changed_saved = deepcopy(changed_tail)
    rebound = bind_data(bound, changed_tail)
    reused = prepare_sampler(built, rebound, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    changed_value, changed_gradient = sampler_value_and_gradient!(reused, similar(u), u)
    @test isfinite(changed_value) && all(isfinite, changed_gradient)
    @test changed_value ≈ value rtol = 1e-12
    @test changed_gradient ≈ gradient rtol = 1e-12 atol = 1e-12
    changed_pointwise = Base.invokelatest(prepare_query(built, rebound, :pointwise), u).y
    @test length.(changed_pointwise) == collect(sizes[1:3])
    @test all(changed_pointwise .≈ pointwise)
    @test isequal(changed_tail, changed_saved)
    @test isequal(selected, saved)
    # refused: data read per index must broadcast with each index's response
    # array, as Julia requires (DimensionMismatch)
    @test_throws "`x` does not broadcast" bindwith(
        program(:(eachindex(t)), :(y[i] .~ Normal.(x[i], sigma))),
        merge(data, Dict(:x => t)))
end

@testset "selected scalar cells broadcast over shared vectors" begin
    ast = quote
        a ~ Normal(0, 1)
        @plate for i in lo:hi
            y[i] .~ Normal.(a .+ shared, s)
        end
    end
    data = (; lo = 1, hi = 1, y = [0.1, 0.2], shared = [-0.3, 0.4, 0.8], s = 0.7)
    plan = lower_rkppl(ast, data; conditioned = (:y,))
    first_bound = bind_data(plan, data)
    built = build_kernel(first_bound)
    u = unconstrain(built.layout, (; a = 0.25))
    programs = Expr[]
    for inputs in (data, merge(data, (; hi = 2)),
            merge(data, (; hi = 0)),
            merge(data, (; shared = Float64[])),
            merge(data, (; shared = collect(range(-0.4, 0.9; length = 7)))),
            merge(data, (; y = [0.1, NaN, Inf, -Inf])))
        saved = deepcopy(inputs)
        bound = bind_data(plan, inputs)
        pointwise(v) = [logpdf.(Normal.(only(v) .+ inputs.shared, inputs.s), inputs.y[i])
            for i in inputs.lo:inputs.hi]
        oracle(v) = logpdf(Normal(), only(v)) +
            sum((sum(p; init = 0.0) for p in pointwise(v)); init = 0.0)
        sampler = prepare_sampler(built, bound, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ oracle(u)
        @test gradient ≈ _cba_fd(oracle, u) rtol = 1e-5 atol = 1e-7
        actual = Base.invokelatest(prepare_query(built, bound, :pointwise), u).y
        expected = pointwise(u)
        @test length(actual) == length(expected)
        @test all(a ≈ b for (a, b) in zip(actual, expected))
        @test bound.n_obs == length(inputs.lo:inputs.hi)
        @test isequal(inputs, saved)
        push!(programs, Base.remove_linenums!(kernel_expr(bound, built.layout)))
    end
    @test all(==(first(programs)), programs)

    # The shared trial vector broadcasts independently in each scalar cell.
    # Flattening first would compare two response values with six trials.
    counts = quote
        p ~ Beta(2, 3)
        @plate for i in lo:hi
            y[i] .~ Binomial.(trials, p)
        end
    end
    inputs = (; lo = 1, hi = 2, y = [1, 2, 99], trials = [2, 3, 4])
    bound = bind_data(lower_rkppl(counts, inputs; conditioned = (:y,)), inputs)
    built_counts = build_kernel(bound)
    v = unconstrain(built_counts.layout, (; p = 0.4))
    expected = [logpdf.(Binomial.(inputs.trials, 0.4), inputs.y[i]) for i in 1:2]
    actual = Base.invokelatest(prepare_query(built_counts, bound, :pointwise), v).y
    @test length(actual) == 2
    @test all(a ≈ b for (a, b) in zip(actual, expected))
    @test Base.invokelatest(prepare_query(built_counts, bound, :likelihood), v) ≈ sum(sum, expected)

    # A shared reduction reads its vector whole; that raw dependency's
    # length does not create extra observations in any cell.
    reduced = quote
        a ~ Normal(0, 1)
        @plate for i in lo:hi
            y[i] .~ Normal.(a + sum(shared), s)
        end
    end
    reduced_data = merge(data, (; hi = 2))
    reduced_bound = bind_data(lower_rkppl(reduced, reduced_data;
        conditioned = (:y,)), reduced_data)
    reduced_build = build_kernel(reduced_bound)
    reduced_u = unconstrain(reduced_build.layout, (; a = 0.25))
    @test Base.invokelatest(prepare_query(reduced_build, reduced_bound, :likelihood), reduced_u) ≈
        sum(logpdf.(Normal(0.25 + sum(data.shared), data.s), data.y))
end

@testset "fixed selected cell arguments keep their outer scope" begin
    program(iterator, location) = quote
        a ~ Normal(0, 1)
        @plate for i in $iterator
            y[i] .~ Normal.($location, exp(a))
        end
    end
    data(n, k) = (; t = zeros(n),
        x = [[0.1 * i + 0.2 * j for j in 1:k] for i in 1:n],
        y = [[0.3 * i - 0.1 * j for j in 1:k] for i in 1:n])
    seed = data(3, 2)
    u = [0.2]
    for iterator in (:(eachindex(t)), :(2:3))
        ast = program(iterator, :(x[i] .+ 1))
        plan = lower_rkppl(ast, keys(seed); conditioned = (:y,))
        built = build_kernel(bind_data(plan, seed))
        programs = Expr[]
        for inputs in (seed, data(5, 4), data(3, 0))
            saved = deepcopy(inputs)
            bound = bind_data(plan, inputs)
            rows = iterator == :(eachindex(t)) ? eachindex(inputs.t) : 2:3
            pointwise(v) = [logpdf.(Normal.(inputs.x[i] .+ 1, exp(only(v))), inputs.y[i])
                for i in rows]
            oracle(v) = logpdf(Normal(), only(v)) +
                sum((sum(p; init = 0.0) for p in pointwise(v)); init = 0.0)
            sampler = prepare_sampler(built, bound, u;
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ oracle(u)
            @test gradient ≈ _cba_fd(oracle, u) rtol = 1e-5 atol = 1e-7
            actual = Base.invokelatest(prepare_query(built, bound, :pointwise), u).y
            expected = pointwise(u)
            @test length(actual) == length(expected)
            @test all(a ≈ b for (a, b) in zip(actual, expected))
            @test bound.n_obs == length(rows)
            @test isequal(inputs, saved)
            push!(programs, Base.remove_linenums!(kernel_expr(bound, built.layout)))
        end
        @test all(==(first(programs)), programs)
    end

    # A scalar response broadcasts against an empty fixed location without
    # evaluating a density. The nonfinite responses are never observed.
    empty = (; t = zeros(3), x = [Float64[] for _ in 1:3], y = [NaN, Inf, -Inf])
    saved_empty = deepcopy(empty)
    ast = program(:(eachindex(t)), :(x[i] .+ 1))
    bound = bind_data(lower_rkppl(ast, keys(empty); conditioned = (:y,)), empty)
    built = build_kernel(bound)
    sampler = prepare_sampler(built, bound, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
    native = [logpdf.(Normal.(empty.x[i] .+ 1, exp(only(u))), empty.y[i]) for i in eachindex(empty.t)]
    @test all(isempty, native)
    @test value ≈ logpdf(Normal(), only(u))
    @test gradient ≈ -u
    @test all(isempty, Base.invokelatest(prepare_query(built, bound, :pointwise), u).y)
    @test bound.n_obs == 3
    @test isequal(empty, saved_empty)

    # Fixed argument materialization keeps the missing-observation guard:
    # negative inputs belong to missing or unselected cells and are never
    # logged. The presence bit follows the same outer selection as y.
    missing_data = (; t = zeros(3), x = [1.0, -1.0, 2.0],
        y = Union{Missing,Float64}[0.1, missing, 0.7])
    offset_missing = (; t = zeros(4), x = [-1.0, 1.5, -1.0, -1.0],
        y = Union{Missing,Float64}[Inf, 0.3, missing, NaN])
    for (iterator, inputs, rows) in ((:(eachindex(t)), missing_data, 1:3),
            (:(2:3), offset_missing, 2:3))
        ast = program(iterator, :(log(x[i])))
        plan = lower_rkppl(ast, keys(inputs); conditioned = (:y,))
        first_bound = bind_data(plan, inputs)
        built = build_kernel(first_bound)
        all_missing = merge(inputs, (; x = fill(-1.0, length(inputs.x)),
            y = Union{Missing,Float64}[missing for _ in inputs.y]))
        programs = Expr[]
        for current in (inputs, all_missing)
            saved = deepcopy(current)
            bound = bind_data(plan, current)
            pointwise(v) = [ismissing(current.y[i]) ? 0.0 :
                logpdf(Normal(log(current.x[i]), exp(only(v))), current.y[i]) for i in rows]
            oracle(v) = logpdf(Normal(), only(v)) + sum(pointwise(v))
            sampler = prepare_sampler(built, bound, u;
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ oracle(u)
            @test gradient ≈ _cba_fd(oracle, u) rtol = 1e-5 atol = 1e-7
            @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈ sum(pointwise(u))
            @test Base.invokelatest(prepare_query(built, bound, :pointwise), u).y ≈ pointwise(u)
            @test isequal(current, saved)
            push!(programs, Base.remove_linenums!(kernel_expr(bound, built.layout)))
        end
        @test first(programs) == last(programs)
        # A first binding with every selected cell missing also retains the
        # grouped observation plate and succeeds without evaluating log(-1).
        absent_bound = bind_data(plan, all_missing)
        absent_built = build_kernel(absent_bound)
        @test Base.invokelatest(prepare_query(absent_built, absent_bound, :likelihood), u) == 0.0
    end

    # Evaluate a data-only shared reduction in its original scope. Its
    # five inputs neither define the two inner entries nor the three cells.
    reduced = merge(seed, (; shared = [0.1, -0.2, 0.4, 0.7, -0.3]))
    saved_reduced = deepcopy(reduced)
    ast = program(:(eachindex(t)), :(sum(shared)))
    bound = bind_data(lower_rkppl(ast, keys(reduced); conditioned = (:y,)), reduced)
    built = build_kernel(bound)
    expected = sum(sum(logpdf.(Normal(sum(reduced.shared), exp(only(u))), yi)) for yi in reduced.y)
    @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈ expected
    @test isequal(reduced, saved_reduced)
end

@testset "observing arrays per index outside a dotted cell follows Julia" begin
    y = [[0.7, 0.3, 0.1], [1.4, 0.6], Float64[]]
    whole = @rkppl begin
        a ~ Normal(0, 1)
        sigma ~ Exponential(1.0)
        y .~ Normal.(a, sigma)
    end
    # refused: `y .~ D.(…)` broadcasts a univariate distribution over the
    # arrays of `y`, which takes no array argument in Julia (standard-Julia
    # semantics, standing @rkppl principle 3)
    @test_throws ContractValidationError whole() | (; y)
    @test_throws "dotted `@plate` cell" whole() | (; y)
    undotted = @rkppl begin
        a ~ Normal(0, 1)
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(y)
            y[i] ~ Normal(a, sigma)
        end
    end
    # refused: an undotted cell observes `y[i]` itself, an array, with a
    # univariate distribution (standard-Julia semantics, principle 3)
    @test_throws "`y[i] .~ D.(…)`" undotted() | (; y)
    data_location = @rkppl begin
        sigma ~ Exponential(1.0)
        y .~ Normal.(x, sigma)
    end
    # refused: the same Julia broadcast over a data operand holding arrays
    @test_throws "holds one array per entry" data_location(; x = y) | (; y)
    mismatched = @rkppl begin
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(x[i], sigma)
        end
    end
    # refused: `x[i]` and `y[i]` must broadcast together, as Julia requires
    # (DimensionMismatch)
    @test_throws "does not broadcast" mismatched(; x = [[0.1, 0.2], [0.3, 0.4], Float64[]]) | (; y)
end

# A model value a cell reads at its index, here a `@scan` trajectory, is
# read by the cell's array plate whole, as any other model value.
@testset "dotted plate cells over arrays read a scan trajectory at the index" begin
    mu = [[10.0, 20.0, 5.0], [7.0, 3.0]]
    y = [[2.4, 3.1, 1.5], [1.9, 1.2]]
    ast = quote
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                h[t] ~ Normal(h[t - 1], 0.3)
            end
        end
        @plate for i in eachindex(mu)
            y[i] .~ Normal.(log.(mu[i]) .+ h[i], 0.5)
        end
    end
    data = (; mu, T = 2, y)
    oracle(u) = logpdf(Normal(), u[1]) + logpdf(Normal(u[1], 0.3), u[2]) +
        sum(sum(logpdf.(Normal.(log.(mu[k]) .+ u[k], 0.5), y[k])) for k in 1:2)
    for source in (data, keys(data))
        bound = bind_data(lower_rkppl(ast, source; conditioned = (:y,)), data)
        built = build_kernel(bound)
        @test coordinate_names(built.layout) == [Symbol("h.1"), Symbol("h.2")]
        sampler = prepare_sampler(built, bound, [0.2, -0.3];
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        for u in ([0.2, -0.3], [-0.5, 0.4])
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ oracle(u) rtol = 1e-12
            fd = [(oracle(u .+ h .* (1:2 .== j)) - oracle(u .- h .* (1:2 .== j))) / 2h
                for j in 1:2 for h in (cbrt(eps()),)]
            @test gradient ≈ fd rtol = 1e-6 atol = 1e-8
        end
    end
end

# The loop's range indexes the cells. A response with fewer entries in all
# than there are cells (some cells empty) binds when the loop iterates
# another array's indices, and every entry a cell observes is validated,
# however many there are.
@testset "dotted plate cells over arrays: fewer entries than cells" begin
    ast = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(total)
            y[i] .~ Normal.(x[i] .+ a, 1)
            total[i] ~ Normal(sum(x[i]) + a, 1)
        end
    end
    oracle(u, d) = logpdf(Normal(), u[1]) +
        sum(sum(logpdf.(Normal.(d.x[i] .+ u[1], 1), d.y[i]); init = 0.0) +
            logpdf(Normal(sum(d.x[i]) + u[1], 1), d.total[i]) for i in eachindex(d.total))
    for d in ((; x = [[1.0], Float64[], [2.0]], y = [[1.1], Float64[], [2.1]],
                total = [1.0, 0.0, 2.0]),
            (; x = [Float64[], Float64[], [0.5]], y = [Float64[], Float64[], [0.4]],
                total = [0.1, -0.2, 0.6]),
            (; x = [[1.0, 2.0], [3.0], [4.0]], y = [[1.1, 2.2], [3.1], [4.2]],
                total = [3.0, 3.0, 4.0])), source in (d, keys(d))
        bound = bind_data(lower_rkppl(ast, source; conditioned = (:y, :total)), d)
        built = build_kernel(bound)
        sampler = prepare_sampler(built, bound, [0.3];
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        for u in ([0.3], [-0.6])
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ oracle(u, d) rtol = 1e-12
            @test gradient ≈ _cba_fd(v -> oracle(v, d), u) rtol = 1e-6 atol = 1e-8
        end
    end
    counts = @rkppl begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(total)
            c[i] .~ Poisson.(exp.(a .+ x[i]))
            total[i] ~ Normal(sum(x[i]) + a, 1)
        end
    end
    # refused: a Poisson observation is a non-negative integer, including the
    # last entry of the last cell
    @test_throws "Poisson response must be non-negative integers" counts(;
        x = [[0.1, 0.2], [0.3], [0.4, 0.5]]) | (; c = [[1, 2], [0], [3, -1]],
        total = [0.3, 0.3, 0.9])
end

# A cell value that is a branch its operands' concrete types decide, Stan's
# scalar and array `+` as a generated model writes it (inline, or a spliced
# function-shaped kernel), costs a native Reverse gradient what its taken arm
# costs alone: RK lowers the cell with that arm in its place (RK 0.1.357, snag
# `type-decided-bra-2686ef6f`). Before, each cell materialized the arm's
# operands and result: 42,560 B in 406 allocations over 100 cells, against
# 80 B in one. The cells' rows differ: identical rows run once.
ReactiveKernels.@kernel _cba_stan_add(x, y) = begin
    value = typeof(x) <: Number || typeof(y) <: Number ? x .+ y : x + y
    return value
end

@testset "a cell branch its operand types decide costs what its arm costs" begin
    u = [0.1, -0.2, 0.3]
    function gradient_bytes(cell, d)
        body = Expr(:block, cell.args..., :(y[i] .~ Normal.(m, sigma)))
        ast = Expr(:block, :(log_k ~ Normal(0, 1)), :(b ~ Normal(0, 1)),
            :(sigma ~ Exponential(1.0)), Expr(:macrocall, Symbol("@plate"),
                LineNumberNode(1), Expr(:for, :(i = eachindex(t)), body)))
        bound = bind_data(lower_rkppl(ast, d; conditioned = (:y,),
            mod = @__MODULE__), d)
        sampler = prepare_sampler(build_kernel(bound), bound, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        g = similar(u)
        sampler_value_and_gradient!(sampler, g, u)
        sampler_value_and_gradient!(sampler, g, u)
        bytes = @allocated sampler_value_and_gradient!(sampler, g, u)
        value, _ = sampler_value_and_gradient!(sampler, g, u)
        (; value, g = copy(g), bytes)
    end
    data(n) = (; t = [collect(range(0.5, 2.0; length = 5)) .+ 0.01 * c for c in 1:n],
                 y = [fill(0.4, 5) .+ 0.001 * c for c in 1:n])
    arm = quote m = b .+ t[i] .* exp(log_k) end
    inline = quote
        v = t[i] .* exp(log_k)
        m = typeof(b) <: Number ? b .+ v : b + v
    end
    spliced = quote m = _cba_stan_add(b, t[i] .* exp(log_k)) end
    arm_bytes = Int[]
    for n in (20, 80)
        d = data(n)
        alone = gradient_bytes(arm, d)
        push!(arm_bytes, alone.bytes)
        for cell in (inline, spliced)
            taken = gradient_bytes(cell, d)
            @test taken.value == alone.value
            @test taken.g == alone.g
            @test taken.bytes == alone.bytes
        end
    end
    # The arm itself fills no vector per cell: its broadcast composes into the
    # observation plate, which a branch plate reads (RK test_cell_arrays.jl,
    # "a cell value an inner branch plate reads entry by entry composes").
    @test allequal(arm_bytes)
end
