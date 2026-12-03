using Distributions, ReactiveKernels, ReactiveKernelsPPL, Test
using DifferentiationInterface
import Enzyme

_cvc_call(f, args...) = Base.invokelatest(f, args...)

const _CVC_LOOKUPS = Ref(0)
function _cvc_lookup(groups, table)
    _CVC_LOOKUPS[] += 1
    map(groups) do group
        index = findfirst(==(group), table)
        isnothing(index) && error("unknown level $group")
        index
    end
end

const _CVC_CATEGORICAL = @rkppl begin
    probability ~ Beta(2, 2)
    @plate for i in eachindex(y)
        probabilities[i] = [probability * x[i], 1 - probability * x[i]]
        y[i] ~ Categorical(probabilities[i])
    end
end

@testset "a keyed cell observation reads supplied probabilities" begin
    data = (; x = [0.5, 0.5], y = [1, 2])
    fitted = bind_data(lower_rkppl(_CVC_CATEGORICAL, data; conditioned = (:y,)), data)
    built = build_kernel(fitted)
    supplied = (; x = [9.0, 9.0], y = data.y, probabilities = [[0.7, 0.3], [0.6, 0.4]])
    reader = prepare(built.spec; have = keys(supplied), want = :likelihood, bound = supplied)
    @test _cvc_call(reader) ≈ log(0.7) + log(0.4)
end

@rkppl _cvc_member(groups, table) = begin
    z[1:length(table)] .~ Normal.(0, 1)
    idx = _cvc_lookup(groups, table)
    value = z[idx]
    return sum(value)
end

const _CVC_MODEL = @rkppl begin
    gain ~ Normal(0, 1)
    @plate for i in eachindex(groups)
        cells[i] ~ _cvc_member(groups[i], tables[i])
        y[i] ~ Normal(cells[i], 1)
    end
    score = gain * sum(cells)
end

_cvc_nodes(ex) = ex isa Expr ? 1 + sum(_cvc_nodes, ex.args; init = 0) : 1

@testset "supplied per-cell values cut their producers" begin
    training = (; groups = [[1, 2], [1]], tables = [[1, 2], [1]], y = zeros(2))
    saved = deepcopy(training)
    fitted = bind_data(lower_rkppl(_CVC_MODEL, training; conditioned = (:y,)), training)
    built = build_kernel(fitted)
    u = zeros(built.layout.total)
    gain_position = only(e.offset for e in built.layout.entries if e.name === :gain)
    u[gain_position] = 2.5
    source = string(kernel_expr(fitted, built.layout))
    counts = Int[]
    dynamic = prepare(built.spec;
        have = (:groups, Symbol("cells.idx"), Symbol("cells.z")), want = :cells)

    # Keep the fitted point and tables while supplying larger latent cells,
    # reordered/repeated positions, empty members and a changed cell count.
    # Every raw group is absent from the fitted table, so a stale lookup fails.
    for (groups, idx, z) in (
            ([[8, 9, 10], [8, 9]], [[1, 2, 3], [1, 2]],
                [[0.4, -0.2, 1.3], [2.0, -0.7]]),
            ([[8, 9], Int[]], [[3, 1], Int[]],
                [[2.0, 4.0, -1.0], Float64[]]),
            ([[8, 9, 8], [9], Int[]], [[2, 1, 2], [1], Int[]],
                [[0.5, -0.3], [1.2], Float64[]]),
            ([Int[8, 9] for _ in 1:64], [Int[2, 1] for _ in 1:64],
                [[0.2 * i, 0.5] for i in 1:64]),
            (Vector{Int}[], Vector{Int}[], Vector{Float64}[]))
        supplied = (; groups, tables = training.tables, var"cells.idx" = idx)
        before = deepcopy((u, supplied, z))
        expected = [sum(zi[ii]) for (zi, ii) in zip(z, idx)]
        _CVC_LOOKUPS[] = 0
        reader = prepare(built.spec;
            have = (:unconstrained, Symbol("cells.z"), keys(supplied)...),
            want = :cells, bound = supplied)
        @test _cvc_call(reader, u, z) ≈ expected
        @test _cvc_call(reader, u .+ 0.3, z) ≈ expected
        @test _cvc_call(dynamic, groups, idx, z) ≈ expected
        @test _CVC_LOOKUPS[] == 0
        @test !occursin("_cvc_lookup", string(code_expr(reader)))
        isempty(groups) || push!(counts, _cvc_nodes(code_expr(reader)))

        # A supplied deterministic column also cuts both the lookup and the
        # latent producer, without either of their inputs in HAVE.
        from_value = prepare(built.spec; have = (:groups, Symbol("cells.value")),
            want = :cells, bound = (; groups))
        @test _cvc_call(from_value, [zi[ii] for (zi, ii) in zip(z, idx)]) ≈ expected
        @test _CVC_LOOKUPS[] == 0

        # Ordinary reverse sees the remaining live parameter and no stale
        # latent geometry. Compare it with independent Julia arithmetic.
        # Retain the fitted packing inputs for the unchanged parameter point.
        bound_score = (; ReactiveKernelsPPL._query_bound(fitted)...,
            supplied..., var"cells.z" = z)
        score = prepare(built.spec; have = (:unconstrained, keys(bound_score)...),
            want = :score, bound = bound_score)
        native(v) = v[gain_position] * sum(expected; init = 0.0)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        @test _cvc_call(score, u) ≈ native(u)
        @test Base.invokelatest(DifferentiationInterface.gradient, score, backend, u) ≈
            DifferentiationInterface.gradient(native, backend, u)
        @test _CVC_LOOKUPS[] == 0
        @test isequal((u, supplied, z), before)
    end
    # Data-derived counts stay in retained loops; the emitted expression
    # does not grow with the number or size of supplied cells.
    @test allequal(counts)
    @test string(kernel_expr(fitted, built.layout)) == source
    @test isequal(training, saved)

    # Cutting z alone still computes the authored lookup when it is needed.
    valid = (; groups = [[2, 1], [1]], tables = training.tables)
    read_z = prepare(built.spec; have = (Symbol("cells.z"), keys(valid)...),
        want = :cells, bound = valid)
    @test _cvc_call(read_z, [[3.0, 5.0], [-2.0]]) == [8.0, -2.0]
    @test_throws "unknown level" prepare(built.spec;
        have = (Symbol("cells.z"), :groups, :tables), want = :cells,
        bound = (; groups = [[8], [9]], tables = training.tables))
end

# Indexed deterministic outputs on an ordinary level plate keep the same
# cut semantics, even when two outputs share a bare cell local.
const _CVC_WORK = Ref(0)
_cvc_work(x) = (_CVC_WORK[] += 1; exp(x))
const _CVC_LEVELS = @rkppl begin
    u[levels(g)] .~ Normal.(0, 1)
    @plate for k in levels(g)
        unused = error("unread cell local")
        shared = _cvc_work(u[k])
        first[k] = shared + 1
        second[k] = 2 * first[k] + shared
    end
    y .~ Normal.(second[g], 1)
end

@testset "public cell cuts preserve sharing of private locals" begin
    data = (; g = [1, 2, 1], y = zeros(3))
    fitted = bind_data(lower_rkppl(_CVC_LEVELS, data; conditioned = (:y,)), data)
    built = build_kernel(fitted)
    point = [0.2, -0.4]
    all_outputs = prepare(built.spec; have = (:unconstrained, :g),
        want = (:first, :second), bound = (; g = data.g))
    _CVC_WORK[] = 0
    actual = _cvc_call(all_outputs, point)
    @test actual[1] ≈ exp.(point) .+ 1
    @test actual[2] ≈ 3 .* exp.(point) .+ 2
    @test _CVC_WORK[] == 2

    cut = prepare(built.spec; have = (:unconstrained, :g, :first),
        want = :second, bound = (; g = data.g))
    @test _cvc_call(cut, point, [10.0, 20.0]) ≈ [20.0, 40.0] .+ exp.(point)
end
