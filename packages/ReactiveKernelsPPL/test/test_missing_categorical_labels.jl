module MissingCategoricalLabelsTests

# Labels observed under a categorical law whose probabilities are not a
# sampled simplex take the whole-event `LogDensity` route
# (`_vector_observation_rhs`): given probabilities (`y .~ Categorical(p)`,
# `y .~ Categorical.(ps)`, a plate's `y[i] ~ Categorical(p)`) and computed
# ones alike. Their missing entries are skipped as a response's are: binding
# owns a concrete label array beside a presence mask the program reads, so one
# program serves every absence pattern of a missing-admitting array (todo
# `ReactiveKernels:wren:discrete:missing-labels/todos/2026-12-04T16-38-51-257-0gnypq4`).
# An observation whose events span several entries cannot skip one entry and
# is refused at binding, never evaluated at `missing`.

using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test
using ReactiveKernelsPPL: ContractValidationError

include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

_nodes(x) = 0
_nodes(x::Expr) = 1 + sum(_nodes, x.args; init = 0)
_nodes(x::ReactiveKernels._PlateProgram) = _nodes(x.ast)
_loops(x) = 0
_loops(x::Expr) = (x.head in (:for, :while)) + sum(_loops, x.args; init = 0)
_loops(x::ReactiveKernels._PlateProgram) = _loops(x.ast)

_softmax(b) = exp.(b .- maximum(b)) ./ sum(exp.(b .- maximum(b)))
_present(y) = [i for i in eachindex(y) if !ismissing(y[i])]

const _P = [0.2, 0.3, 0.5]

# Labels from known class frequencies beside a regression on `z`: the
# categorical term carries no parameter, the regression does.
const _GIVEN = (
    shared = quote
        a ~ Normal(0, 1)
        z .~ Normal.(a, 1.0)
        y .~ Categorical(p)
    end,
    dotted = quote
        a ~ Normal(0, 1)
        z .~ Normal.(a, 1.0)
        y .~ Categorical.(ps)
    end,
    plate = quote
        a ~ Normal(0, 1)
        z .~ Normal.(a, 1.0)
        @plate for i in eachindex(y)
            y[i] ~ Categorical(p)
        end
    end,
)

# Class probabilities from intercepts: the categorical term carries every
# parameter, so its skipped entries must also leave the gradient alone.
const _INTERCEPTS = (
    shared = quote
        b[1:3] .~ Normal.(0, 1)
        q = exp.(b) ./ sum(exp.(b))
        y .~ Categorical(q)
    end,
    plate = quote
        b[1:3] .~ Normal.(0, 1)
        @plate for i in eachindex(y)
            q = exp.(b) ./ sum(exp.(b))
            y[i] ~ Categorical(q)
        end
    end,
)

function _patterns(n)
    some = Union{Missing,Int}[isodd(i) ? mod1(i, 3) : missing for i in 1:n]
    full = [mod1(2i, 3) for i in 1:n]
    return (; some, none_int = full, none_union = Vector{Union{Missing,Int}}(full),
        all_union = Vector{Union{Missing,Int}}(fill(missing, n)), all_missing = fill(missing, n))
end

_bind(ast, data) = bind_data(lower_rkppl(ast, data; conditioned = keys(data),
    mod = @__MODULE__), data)
_enzyme(built, bound, u) =
    prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))

@testset "missing labels under given categorical probabilities are skipped" begin
    texts = Dict{Symbol,Vector{String}}()
    sizes = Dict{Tuple{Symbol,Int},Tuple{Int,Int,Int}}()
    for (spelling, ast) in pairs(_GIVEN), n in (5, 9), (pattern, y) in pairs(_patterns(n))
        z = collect(range(-0.4, 0.6; length = 4))
        ps = [_softmax([0.1i, -0.2i]) for i in 1:n]
        data = spelling === :dotted ? (; y, ps, z) : (; y, p = _P, z)
        saved = deepcopy(data)
        bound = _bind(ast, data)
        built = build_kernel(bound)
        # Presence is a data column whenever the array admits `missing`.
        @test haskey(bound.columns, :_rkppl_present_y) == (Missing <: eltype(y))
        @test eltype(bound.columns[:y]) === Int
        @test size(bound.columns[:y]) == size(y)
        law(i) = Categorical(spelling === :dotted ? ps[i] : _P)
        labels = sum((logpdf(law(i), y[i]) for i in _present(y)); init = 0.0)
        oracle(u) = logpdf(Normal(), u[1]) + sum(logpdf.(Normal.(u[1], 1.0), z)) + labels
        gradient_oracle(u) = [-u[1] + sum(z .- u[1])]
        sampler = _enzyme(built, bound, [0.3])
        for u in ([0.3], [-0.7])
            @test Base.invokelatest(prepare_query(built, bound, :sampler), u) ≈ oracle(u)
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ oracle(u)
            @test gradient ≈ gradient_oracle(u)
            pw = Base.invokelatest(prepare_query(built, bound, :pointwise), u).y
            @test size(pw) == size(y)
            @test pw ≈ [ismissing(y[i]) ? 0.0 : logpdf(law(i), y[i]) for i in eachindex(y)]
        end
        @test isequal(data, saved)
        if Missing <: eltype(y) && eltype(y) !== Missing
            push!(get!(texts, spelling, String[]), string(kernel_expr(bound, built.layout)))
        end
        if pattern === :some
            emitted = ReactiveKernels.code_expr(sampler.kernel)
            sizes[(spelling, n)] = (_nodes(kernel_expr(bound, built.layout)), _nodes(emitted),
                _loops(emitted))
            @test _loops(emitted) > 0
        end
    end
    # One program serves every absence pattern and length of one element type.
    for (spelling, t) in texts
        @test allequal(t)
    end
    # Data lengths change storage and runtime iteration, not emitted bodies.
    for spelling in keys(_GIVEN)
        @test sizes[(spelling, 5)] == sizes[(spelling, 9)]
    end
end

@testset "skipped labels leave the ordinary gradient of their probabilities" begin
    for (spelling, ast) in pairs(_INTERCEPTS), (pattern, y) in pairs(_patterns(6))
        data = (; y)
        saved = deepcopy(data)
        bound = _bind(ast, data)
        built = build_kernel(bound)
        present = _present(y)
        oracle(b) = sum(logpdf.(Normal(), b)) +
            sum((log(_softmax(b)[y[i]]) for i in present); init = 0.0)
        # d/db_k: the prior's -b_k, and each present label's 1{y = k} - q_k.
        gradient_oracle(b) = -b .+ sum((((1:3) .== y[i]) .- _softmax(b) for i in present);
            init = zeros(3))
        sampler = _enzyme(built, bound, zeros(3))
        for b in ([0.2, -0.4, 0.1], [-1.3, 0.5, 0.9])
            u = unconstrain(built.layout, (; b))
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ oracle(b)
            @test gradient ≈ gradient_oracle(b)
        end
        @test isequal(data, saved)
    end
end

@testset "a missing label inside a computed plate cell is skipped" begin
    # Topic mixtures: each word's probabilities are a column mixture, computed
    # in its plate cell from Dirichlet parameters.
    ast = quote
        eachcol(theta[1:2, 1:M]) .~ Dirichlet(ones(2))
        eachcol(phi[1:V, 1:2]) .~ Dirichlet(ones(V))
        @plate for i in eachindex(w)
            w[i] ~ Categorical(phi * theta[:, doc[i]])
        end
    end
    for w in (Union{Missing,Int}[1, missing, 3, 2], Union{Missing,Int}[1, 2, 3, 2],
            Union{Missing,Int}[missing, missing, missing, missing])
        data = (; M = 2, V = 3, doc = [1, 1, 2, 2], w)
        bound = _bind(ast, data)
        built = build_kernel(bound)
        u = [0.2, -0.3, 0.1, -0.2, 0.3, -0.4]
        q = constrain(built.layout, u)
        oracle = sum((logpdf(Categorical(q.phi * q.theta[:, data.doc[i]]), w[i])
            for i in _present(w)); init = 0.0)
        @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈ oracle atol = 1e-12
        direct = v -> Base.invokelatest(prepare_query(built, bound, :sampler), v)
        value, gradient = sampler_value_and_gradient!(_enzyme(built, bound, u), similar(u), u)
        @test value ≈ direct(u) atol = 1e-12
        @test gradient ≈ rk_fd_gradient(direct, u; h = 1e-5) atol = 2e-6 rtol = 2e-5
    end
end

@testset "rebinding refreshes label presence" begin
    data = (; y = Union{Missing,Int}[1, missing, 3], p = _P, z = [0.1, 0.2])
    bound = _bind(_GIVEN.shared, data)
    for y in (Union{Missing,Int}[missing, 2, 3, 1], Union{Missing,Int}[1, 2, 3],
            Union{Missing,Int}[missing, missing])
        rebound = condition(bound; y)
        @test rebound.columns[:_rkppl_present_y] == .!ismissing.(y)
        built = build_kernel(rebound)
        @test Base.invokelatest(prepare_query(built, rebound, :likelihood), [0.3]) ≈
            sum(logpdf.(Normal(0.3, 1.0), data.z)) +
            sum((logpdf(Categorical(_P), y[i]) for i in _present(y)); init = 0.0)
    end
end

# An observation whose events are not the array's entries: skipping one
# entry would change its event and dropping the event would drop its present
# entries, so binding refuses missing entries there.
_quadratic(y, m) = -sum(abs2, y .- m) / 2
const _S = [1.0 0.2 0.0; 0.2 1.0 0.0; 0.0 0.0 1.0]

_refusal(ast, data) = try
    _bind(ast, data)
    nothing
catch e
    e isa ContractValidationError || rethrow()
    sprint(showerror, e)
end

@testset "events spanning several entries refuse missing entries at binding" begin
    y = Union{Missing,Float64}[0.1, missing, 0.3]
    # An undotted law observes its declared value whole.
    for law in (:(MvNormal(fill(a, 3), S)), :(LogDensity(_quadratic, a)))
        whole = quote
            a ~ Normal(0, 1)
            y ~ $law
        end
        message = _refusal(whole, (; y, S = _S))
        @test message !== nothing && occursin("observation y holds missing entries", message) &&
            occursin("observes the whole value", message)
        # The same type without missing entries binds and scores the event.
        complete = _bind(whole, (; y = Union{Missing,Float64}[0.1, 0.2, 0.3], S = _S))
        built = build_kernel(complete)
        @test Base.invokelatest(prepare_query(built, complete, :likelihood), [0.3]) ≈
            (law.args[1] === :MvNormal ? logpdf(MvNormal(fill(0.3, 3), _S), [0.1, 0.2, 0.3]) :
                _quadratic([0.1, 0.2, 0.3], 0.3))
    end
    # Rows of a matrix are the events of `eachrow(Y) .~ …`.
    rows = quote
        a ~ Normal(0, 1)
        eachrow(Y) .~ MvNormal(fill(a, 3), S)
    end
    message = _refusal(rows, (; Y = Union{Missing,Float64}[0.1 missing 0.3; 0.2 0.1 0.0], S = _S))
    @test message !== nothing && occursin("observation Y holds missing entries", message) &&
        occursin("`eachrow(Y)`", message)
    # An array per plate index: its entries' presence is not the observed array's.
    nested = quote
        @plate for m in eachindex(words)
            words[m] .~ Categorical(p)
        end
    end
    message = _refusal(nested,
        (; words = [Union{Missing,Int}[1, missing], Union{Missing,Int}[3]], p = _P))
    @test message !== nothing && occursin("observation words holds arrays with missing entries", message)
    # A caller-owned law observed entry by entry skips them.
    dotted = quote
        a ~ Normal(0, 1)
        y .~ LogDensity.(_quadratic, a)
    end
    bound = _bind(dotted, (; y))
    built = build_kernel(bound)
    @test Base.invokelatest(prepare_query(built, bound, :likelihood), [0.3]) ≈
        _quadratic(0.1, 0.3) + _quadratic(0.3, 0.3)
    @test Base.invokelatest(prepare_query(built, bound, :pointwise), [0.3]).y ≈
        [_quadratic(0.1, 0.3), 0.0, _quadratic(0.3, 0.3)]
end

# JAX reads the labels as the caller has them (missing entries `None`) and
# computes their presence itself: one module across absence patterns.
@testset "jax_source: missing categorical labels" begin
    for (spelling, ast) in pairs(_INTERCEPTS)
        texts = String[]
        for y in (Union{Missing,Int}[1, missing, 3, 2, missing], Union{Missing,Int}[1, 2, 3, 2, 1],
                Union{Missing,Int}[missing, missing, 2])
            bound = _bind(ast, (; y))
            built = build_kernel(bound)
            src = jax_source(built, bound)
            push!(texts, string(src))
            @test occursin("UNTRANSLATED = {}", string(src))
            inputs = first.(only(f for f in src.functions if f.name == "prepare_data").inputs)
            @test inputs == ["y"]
            if rk_jax_available()
                query = prepare_query(built, bound, :sampler)
                for u in ([0.2, -0.4, 0.1], [-1.3, 0.5, 0.9])
                    r = rk_jax_evaluate(src, "log_density", (u, y); grad = true, prepare = true)
                    @test r.value ≈ query(u) rtol = 1e-12
                    @test r.grad ≈ rk_fd_gradient(query, u) rtol = 1e-6
                end
            else
                @test_skip "RK_JAX_PYTHON not set"
            end
        end
        @test allequal(texts)
    end
end

end # module MissingCategoricalLabelsTests
