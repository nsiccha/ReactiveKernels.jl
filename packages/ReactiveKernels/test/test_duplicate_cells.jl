# A summed plate whose bound rows repeat runs once per distinct row, weighted
# by its row count (`src/duplicate_cells.jl`, snag `summed-plates-ov-67f319ae`).
module DuplicateCellAcceptance
using ReactiveKernels, Enzyme, DifferentiationInterface, Test
using LogExpFunctions: log1pexp, logistic, logsumexp, logaddexp
using LinearAlgebra: dot
include("type_stability_audit.jl")
include("prepared_structure.jl")
using .TypeStabilityAudit: findings, ad_call_findings
const RK = ReactiveKernels

# A Bernoulli-logit regression on a bound covariate and response with shared
# coefficients.
@kernel logit_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Bool}) = begin
    alpha::Float64 = coef[1]
    beta::Float64 = coef[2]
    terms = plate(alpha, beta, x, y) do a, b, z, o
        eta = a + b * z
        -log1pexp(ifelse(o, -eta, eta))
    end
    total::Float64 = sum(terms)
    return total
end
# The same, with coefficients whose types only the exemplar proves.
@kernel logit_untyped(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Bool}) = begin
    alpha = coef[1]
    beta = coef[2]
    terms = plate(alpha, beta, x, y) do a, b, z, o
        eta = a + b * z
        -log1pexp(ifelse(o, -eta, eta))
    end
    total::Float64 = sum(terms)
    return total
end
# Ragged rows with an undeclared result, which may be a stored array.
@kernel undeclared_histories(histories::Vector{Vector{Bool}}, p::Vector{Float64}) = begin
    terms = plate(histories) do history
        cells = plate(eachindex(history)) do j
            history[j] ? log(p[j]) : log1p(-p[j])
        end
        sum(cells)
    end
    total = sum(terms)
end
# A direct total and its optional sum of equal cells are two producers of
# the same port. The direct calculation also works without a binding.
@kernel alternative_total(q::Float64, x::Vector{Float64}) = begin
    total::Float64 = sum(abs2, x .+ q)
    cells = plate(x) do xi
        abs2(xi + q)
    end
    @recipe total::Float64 = ReactiveKernels._grouped_sum(cells)
    return total
end

# Intercepts gathered through a bound group index.
@kernel logit_groups(q::Vector{Float64}, idx::Vector{Int}, x::Vector{Float64},
                     y::Vector{Bool}) = begin
    intercept = ReactiveKernels._readonly_gather(q, idx)
    slope::Float64 = q[1]
    terms = plate(intercept, slope, x, y) do a, b, z, o
        eta = a + b * z
        -log1pexp(ifelse(o, -eta, eta))
    end
    total::Float64 = sum(terms)
    return total
end
# Per-cell parameters: the cells differ even where the data repeat.
@kernel logit_latent(z::Vector{Float64}, x::Vector{Float64}, y::Vector{Bool}) = begin
    terms = plate(z, x, y) do a, w, o
        eta = a + w
        -log1pexp(ifelse(o, -eta, eta))
    end
    total::Float64 = sum(terms)
    return total
end

@kernel label_rows(coef::Vector{Float64}, labels, target) = begin
    terms = plate(labels, Ref(target)) do label, reference
        ifelse(isequal(label, reference), coef[1], coef[2])
    end
    total::Float64 = sum(terms)
    return total
end

pick_by_identity(label, reference, a, b) = ifelse(label === reference, a, b)
@kernel identity_rows(coef::Vector{Float64}, labels, target) = begin
    terms = plate(labels, Ref(target)) do label, reference
        pick_by_identity(label, reference, coef[1], coef[2])
    end
    total::Float64 = sum(terms)
    return total
end

# The cell itself asks which array a row is, directly and through a value
# that is the row under another name.
@kernel same_array_rows(coef::Vector{Float64}, labels, target) = begin
    terms = plate(labels, Ref(target)) do label, reference
        ifelse(label === reference, coef[1], coef[2])
    end
    total::Float64 = sum(terms)
    return total
end
@kernel followed_array_rows(coef::Vector{Float64}, labels, target) = begin
    terms = plate(labels, Ref(target)) do label, reference
        kept = vec(label)
        ifelse(kept === reference, coef[1], coef[2])
    end
    total::Float64 = sum(terms)
    return total
end

struct FixedPair <: AbstractVector{Int}
    entries::NTuple{2,Int}
end
Base.size(::FixedPair) = (2,)
Base.getindex(v::FixedPair, i::Int) = v.entries[i]

@kernel transformed_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Int}) = begin
    a::Float64 = coef[1]
    b::Float64 = coef[2]
    location = plate(x) do z
        a + b*z
    end
    rate::Vector{Float64} = exp.(-(exp.(location)))
    terms = plate(y, rate) do o, r
        o*log1p(r)
    end
    total::Float64 = sum(terms)
    return total
end

@kernel fitted_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    a::Float64 = coef[1]
    b::Float64 = coef[2]
    mu = exp.(a .+ b .* x)
    terms = plate(y, mu) do yi, m
        (yi - m)^2
    end
    total::Float64 = sum(terms)
    return total, mu
end

@kernel linear_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    a::Float64 = coef[1]
    b::Float64 = coef[2]
    mu = a .+ b .* x
    terms = plate(y, mu) do yi, m
        (yi - m)^2
    end
    total::Float64 = sum(terms)
    return total, mu
end
# Still sums and products: a number that all rows share, the minus of a whole array, `muladd`.
@kernel constant_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    a::Float64 = coef[1]
    b::Float64 = coef[2]
    mu = a .+ b .* (sqrt(2) .* x .- log(70))
    terms = plate(y, mu) do yi, m
        (yi - m)^2
    end
    total::Float64 = sum(terms)
    return total, mu
end
@kernel minus_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    a::Float64 = coef[1]
    b::Float64 = coef[2]
    mu = -(a .+ b .* x)
    terms = plate(y, mu) do yi, m
        (yi - m)^2
    end
    total::Float64 = sum(terms)
    return total, mu
end
@kernel muladd_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    a::Float64 = coef[1]
    b::Float64 = coef[2]
    mu = muladd.(b, x, a)
    terms = plate(y, mu) do yi, m
        (yi - m)^2
    end
    total::Float64 = sum(terms)
    return total, mu
end
# These cost more than a read: a division, and a sum of values that take an exponential.
@kernel divided_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    a::Float64 = coef[1]
    b::Float64 = coef[2]
    mu = (a .+ x) ./ b
    terms = plate(y, mu) do yi, m
        (yi - m)^2
    end
    total::Float64 = sum(terms)
    return total, mu
end
@kernel shifted_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
    a::Float64 = coef[1]
    b::Float64 = coef[2]
    rate = exp.(b .* x)
    mu = a .+ rate
    terms = plate(y, mu) do yi, m
        (yi - m)^2
    end
    total::Float64 = sum(terms)
    return total, mu
end

flipped(x) = x
Base.Broadcast.broadcasted(::typeof(flipped), xs::Vector{Float64}) = reverse(xs)
@kernel reversed_rows(coef::Vector{Float64}, x::Vector{Float64}, y::Vector{Int}) = begin
    location = plate(x) do z
        coef[1] + coef[2] * z
    end
    flipped_location = flipped.(location)
    terms = plate(y, flipped_location) do o, z
        o * z
    end
    total::Float64 = sum(terms)
    return total
end

# A whole-event mixture: one component governs a whole (ragged) history, and
# each position's lazy branch reads the history. The capture-recapture shape:
# the varying operand is one bound `Vector{Bool}` per cell.
@kernel event_law(observed::Vector{Bool}, P::Matrix{Float64}, w::Vector{Float64}) = begin
    components = plate(1:length(w)) do k
        cells = plate(1:length(observed)) do i
            cell::Float64 = observed[i] ? log(P[i, k]) : log1p(-P[i, k])
            cell
        end
        sum(cells)
    end
    log_weights = log.(w)
    weighted = plate(components, log_weights) do s, lw
        s + lw
    end
    return logsumexp(weighted)
end
@kernel histories_model(p::Vector{Float64}, histories::Vector{Vector{Bool}},
                        absent::Vector{Float64}, omega::Float64) = begin
    terms = plate(histories) do h
        P = hcat(p, absent)
        w = [omega, 1 - omega]
        event_law(h, P, w)
    end
    total::Float64 = sum(terms)
    return total
end
# A lane index whose bound gather preparation caches: the cell no longer
# reads the index, only the gathered value.
@kernel indexed_logs(s::Vector{Float64}, values::Vector{Float64},
                     idx::Vector{Int}) = begin
    terms = plate(idx) do i
        cell::Float64 = log(values[i] * s[1])
        cell
    end
    total::Float64 = sum(terms)
    return total
end

# A gathered operand the cell ignores: the gather still reads every row.
@kernel unread_gather(q::Vector{Float64}, idx::Vector{Int}, x::Vector{Float64}) = begin
    gathered = ReactiveKernels._readonly_gather(q, idx)
    terms = plate(gathered, x) do a, z
        cell::Float64 = log(z * q[1])
        cell
    end
    total::Float64 = sum(terms)
    return total
end

function histories_oracle(p, histories, absent, omega)
    sum(histories; init = 0.0) do h
        a = sum(i -> h[i] ? log(p[i]) : log1p(-p[i]), eachindex(h); init = 0.0)
        b = sum(i -> h[i] ? log(absent[i]) : log1p(-absent[i]), eachindex(h); init = 0.0)
        logaddexp(log(omega) + a, log(1 - omega) + b)
    end
end

function rows_oracle(coef, x, y)
    value = 0.0; g = zero(coef)
    for i in eachindex(x)
        s = (y[i] ? -1 : 1) * (coef[1] + coef[2] * x[i])
        value -= log1pexp(s)
        d = -logistic(s) * (y[i] ? -1 : 1)
        g[1] += d; g[2] += d * x[i]
    end
    value, g
end
function groups_oracle(q, idx, x, y)
    value = 0.0; g = zero(q)
    for i in eachindex(x)
        s = (y[i] ? -1 : 1) * (q[idx[i]] + q[1] * x[i])
        value -= log1pexp(s)
        d = -logistic(s) * (y[i] ? -1 : 1)
        g[idx[i]] += d; g[1] += d * x[i]
    end
    value, g
end
grouped(k) = any(op -> op === RK._cell_multiplicity_weighted, RK._kernel_ops(k))
# The row counts of the grouped plates: the constants named `<cells>_multiplicity`.
multiplicities(k) = [r.op.value for r in getfield(k, :lowered_recipes)
                     if r.op isa RK._BoundConstant &&
                        endswith(string(only(r.outputs).name), "_multiplicity")]
function verify(k, u, ref; active = :coef)
    pristine = copy(u)
    @test k(u) ≈ ref[1] rtol = 1e-12
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), u; active,
                    native_forward_batch = false)
    g = zero(u); v, _ = ad_value_and_gradient!(ad, g, u)
    @test v ≈ ref[1] rtol = 1e-12
    @test g ≈ ref[2] rtol = 1e-11 atol = 1e-11
    @test u == pristine
end

# 120 rows, 12 distinct (x, y) pairs.
const X = repeat([-1.0, 0.0, 0.5, 2.0], 30)
const Y = repeat([true, false, false], 40)

@testset "duplicate cells: one weighted cell per distinct row" begin
    coef = [0.3, -0.7]
    x, y = copy(X), copy(Y)
    k = prepare(logit_rows; bound = (; x, y))
    @test grouped(k)
    counts = only(multiplicities(k))
    @test sum(counts) == length(x)
    @test length(counts) == length(unique(zip(x, y)))
    # Grouping adds only a scalar count * value. It must not hide a
    # straight-line cell from the softplus vectorization pass.
    @test occursin("_vector_log1pexp", string(code_expr(k))) == (RK._vector_doubles() >= 4)
    verify(k, coef, rows_oracle(coef, x, y))
    verify(k, [-1.2, 0.4], rows_oracle([-1.2, 0.4], x, y))
    @test x == X && y == Y
    @test isempty(findings(k, (Vector{Float64},)))
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), coef; active = :coef,
                    native_forward_batch = false)
    @test isempty(ad_call_findings(ad, coef))
end

@testset "duplicate cells: rebinding shares the grouped template" begin
    cache = PreparationCache(); coef = [0.3, -0.7]
    k1 = prepare!(cache, logit_rows; bound = (x = copy(X), y = copy(Y)))
    x2 = repeat([1.5, -0.5], 50); y2 = repeat([true, false, true, true, false], 20)
    k2 = prepare!(cache, logit_rows; bound = (x = x2, y = y2))
    @test grouped(k1) && grouped(k2)
    @test k1.f === k2.f
    verify(k2, coef, rows_oracle(coef, x2, y2))
    # Earlier kernels keep their own groups after a rebinding.
    verify(k1, coef, rows_oracle(coef, X, Y))
    # Rows that barely repeat keep the plate's own loop: another program.
    # Match logit_rows' authored Vector{Bool} input; dotted predicates make
    # a BitVector, which is a different Julia argument type.
    x3 = [sin(i / 3) for i in 1:60]; y3 = Bool[isodd(i) for i in 1:60]
    k3 = prepare!(cache, logit_rows; bound = (x = x3, y = y3))
    @test !grouped(k3)
    @test k3.f !== k1.f
    verify(k3, coef, rows_oracle(coef, x3, y3))
    # No rows: the plate's own loop, which adds nothing.
    k0 = prepare!(cache, logit_rows; bound = (x = Float64[], y = Bool[]))
    @test !grouped(k0)
    @test k0(coef) == 0.0
end

@testset "duplicate cells: rebinding shares the vectorized program" begin
    p = [0.3 0.1; 0.7 0.4; 0.2 0.6]
    for reuse in (false, true)
        cache = PreparationCache()
        for rows in ([[true, false, true], [false, true]], [[true], [false, false, true]])
            histories = repeat(rows, 30)
            k = prepare!(cache, undeclared_histories; bound = (; histories))
            @test grouped(k)
            expected = [sum(sum(h[j] ? log(q[j]) : log1p(-q[j]) for j in eachindex(h))
                            for h in histories) for q in eachcol(p)]
            @test vectorize(k; batched = :p, reuse)(p) ≈ expected
            @test length(k.rebinding.products) == 1
        end
    end
end

@testset "duplicate cells: gathers through a bound index" begin
    q = [0.2, -0.4, 0.9, 0.1]
    idx = repeat([1, 2, 3, 4, 2], 24); x = repeat([0.5, -1.0, 0.5], 40)
    y = repeat([true, false], 60)
    k = prepare(logit_groups; bound = (; idx, x, y))
    @test grouped(k)
    @test length(only(multiplicities(k))) == length(unique(zip(idx, x, y)))
    # The gather's index runs no longer apply.
    @test !any(op -> op === RK._readonly_gather_runs, RK._kernel_ops(k))
    verify(k, q, groups_oracle(q, idx, x, y); active = :q)
    verify(k, -q, groups_oracle(-q, idx, x, y); active = :q)
    @test isempty(findings(k, (Vector{Float64},)))
    # An out-of-range index is still read.
    invalid = prepare(logit_groups; bound = (idx = fill(5, 32), x = fill(0.5, 32),
                                             y = fill(true, 32)))
    @test grouped(invalid)
    @test_throws BoundsError invalid(q)
end

@testset "duplicate cells: rows of per-cell arrays and unread lane indices" begin
    # 40 ragged histories, 4 distinct.
    base = [Bool[0, 0, 0, 0], Bool[0, 1, 1, 0], Bool[1, 0], Bool[0, 0, 1]]
    histories = base[repeat([1, 2, 1, 3, 1, 4, 2, 1, 3, 1], 4)]
    absent = zeros(4); omega = 0.7
    k = prepare(histories_model; bound = (; histories, absent, omega))
    @test grouped(k)
    @test sort(only(multiplicities(k))) ==
          sort([count(==(h), histories) for h in unique(histories)])
    p = [0.3, 0.45, 0.6, 0.2]
    value = histories_oracle(p, histories, absent, omega)
    @test k(p) ≈ value rtol = 1e-12
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), p; active = :p,
                    native_forward_batch = false)
    g = zero(p); v, _ = ad_value_and_gradient!(ad, g, p)
    @test v ≈ value rtol = 1e-12
    step = 1e-6
    fd = map(eachindex(p)) do i
        e = zeros(length(p)); e[i] = step
        (histories_oracle(p .+ e, histories, absent, omega) -
         histories_oracle(p .- e, histories, absent, omega)) / (2step)
    end
    @test g ≈ fd rtol = 1e-6
    @test isempty(findings(k, (Vector{Float64},)))
    # A position no history takes keeps its arm untaken: at p[1] = 1 every
    # history must capture at position 1, and the gradient stays finite.
    captured = [Bool[1, 0], Bool[1, 1], Bool[1, 0], Bool[1, 0]]
    k = prepare(histories_model; bound = (histories = captured, absent = [0.5, 0.5],
                                          omega = 0.6))
    @test grouped(k)
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), [1.0, 0.4]; active = :p,
                    native_forward_batch = false)
    g = zeros(2); ad_value_and_gradient!(ad, g, [1.0, 0.4])
    @test all(isfinite, g)

    # The cell reads `values[i]`, which preparation caches per row, and not
    # `i`: rows group by the cached value.
    values = [2.0, 3.0, 2.0]
    idx = repeat([1, 2, 3, 1], 6)
    k = prepare(indexed_logs; bound = (; values, idx))
    @test grouped(k)
    @test sort(only(multiplicities(k))) == [6, 18]
    @test k([0.5]) ≈ sum(log(values[i] * 0.5) for i in idx) rtol = 1e-13
    ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), [0.5]; active = :s,
                    native_forward_batch = false)
    g = zeros(1); ad_value_and_gradient!(ad, g, [0.5])
    @test only(g) ≈ length(idx) / 0.5 rtol = 1e-12
    # Its first throwing row still throws.
    bad = prepare(indexed_logs; bound = (values = [2.0, -1.0], idx = repeat([1, 2], 8)))
    @test grouped(bad)
    @test_throws DomainError bad([0.5])

    # A gather the cell ignores still tells rows apart: every index is read,
    # and an out-of-range one still throws.
    x = repeat([2.0, 3.0], 12)
    k = prepare(unread_gather; bound = (idx = repeat([1, 2, 3], 8), x))
    @test length(only(multiplicities(k))) == length(unique(zip(repeat([1, 2, 3], 8), x)))
    @test k([0.5, 1.0, 2.0]) ≈ sum(log.(x .* 0.5)) rtol = 1e-13
    invalid = prepare(unread_gather; bound = (idx = vcat(fill(1, 23), 9), x))
    @test_throws BoundsError invalid([0.5, 1.0, 2.0])
end

@testset "duplicate cells: which plates are grouped" begin
    coef = [0.3, -0.7]
    x, y = copy(X), copy(Y)
    # Untyped shared operands: the exemplar proves them numbers.
    k = prepare(logit_untyped; bound = (; x, y), exemplars = (coef,))
    @test grouped(k)
    verify(k, coef, rows_oracle(coef, x, y))
    # Without it they are not proven shared, and the plate keeps its loop.
    k = prepare(logit_untyped; bound = (; x, y))
    @test !grouped(k)
    verify(k, coef, rows_oracle(coef, x, y))
    # `simplify = false` keeps the plate's own loop.
    k = prepare(logit_rows; bound = (; x, y), simplify = false)
    @test !grouped(k)
    verify(k, coef, rows_oracle(coef, x, y))
    # A plate read cell by cell keeps its loop.
    query = prepare(logit_rows; bound = (; x, y), want = (:terms, :total))
    @test !grouped(query)
    terms, total = query(coef)
    @test length(terms) == length(x)
    @test total ≈ rows_oracle(coef, x, y)[1] rtol = 1e-12
    # A per-cell parameter makes every cell its own.
    z = collect(range(-1, 1; length = length(x)))
    k = prepare(logit_latent; bound = (; x, y))
    @test !grouped(k)
    @test k(z) ≈ sum(-log1pexp((y[i] ? -1 : 1) * (z[i] + x[i])) for i in eachindex(x))
    lanes_and_counts(values, indices = ()) = (g = RK._cell_groups(values, indices, ()); (g.lanes, g.counts))
    # Repeated NaNs with identical bits share a row.
    @test lanes_and_counts(([0.0, -0.0, 0.0, -0.0], trues(4))) == ([1, 2], [2, 2])
    @test lanes_and_counts(([NaN, 1.0, NaN],)) == ([1, 2], [2, 1])
end

@testset "identity-sensitive floating-point row labels" begin
    # A cell can distinguish signed zero and the payload of a NaN with ===.
    # Each distinct bit pattern intentionally retains its own representative.
    n1, n2 = reinterpret.(Float64, (0x7ff8000000000001, 0x7ff8000000000002))
    labels = repeat([0.0, -0.0, n1, n2], 4)
    q = [0.8, -0.5]
    for target in (0.0, n2)
        k = prepare(identity_rows; bound = (; labels, target))
        @test only(multiplicities(k)) == fill(4, 4)
        verify(k, q, (4q[1] + 12q[2], [4.0, 12.0]))
    end
end

@testset "bound row labels keep their values and multiplicities" begin
    coef = [0.8, -0.5]
    cache = PreparationCache()
    for (labels, target) in ((["a", "b", "a", "b", "a"], "a"),
                             ([:b, :a, :b, :a, :b], :a),
                             (Union{Missing,Int}[1, missing, 1, missing, 1], missing),
                             (FixedPair.([(1, 2), (2, 1), (1, 2), (2, 1), (1, 2)]), FixedPair((2, 1))))
        k = prepare!(cache, label_rows; bound = (; labels, target))
        @test grouped(k)
        n = count(isequal(target), labels)
        g = Float64[n, length(labels) - n]
        verify(k, coef, (sum(coef .* g), g))
    end
end

@testset "a cell that asks which array a row is keeps each array as its own row" begin
    a = [1, 2]
    b = copy(a)
    labels = [a, b, a, b, a]
    q = [0.8, -0.5]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for spec in (same_array_rows, followed_array_rows)
        # The reference arrives with each call, so the comparison stays in the
        # cell: two arrays, three and two rows, whatever their contents.
        k = prepare(spec; bound = (; labels))
        @test grouped(k)
        @test only(multiplicities(k)) == [3, 2]
        for (target, counts) in ((a, [3.0, 2.0]), (b, [2.0, 3.0]), (copy(a), [0.0, 5.0]))
            @test k(q, target) ≈ sum(q .* counts)
            ad = prepare_ad(k, backend, q, target; active = :coef, native_forward_batch = false)
            value, gradient = ad_value_and_gradient(ad, q, target)
            @test value ≈ sum(q .* counts)
            @test gradient ≈ counts
        end
    end
end

# A row that is an array, used whole by functions of Base and LinearAlgebra,
# through a value built from it, and by a nested plate.
@kernel array_rows(coef::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    terms = plate(rows) do row
        table = hcat(fill(coef[1], length(row)), row)
        cells = plate(eachindex(row)) do i
            abs2(table[i, 1] - table[i, 2])
        end
        sum(cells) + coef[2] * (sum(abs2, row) + dot(row, row) + sum(row .* row))
    end
    total::Float64 = sum(terms)
    return total
end
function array_rows_oracle(coef, rows)
    value = sum(sum(abs2, coef[1] .- row; init = 0.0) + 3coef[2] * sum(abs2, row; init = 0.0)
                for row in rows; init = 0.0)
    da = sum(2 * sum(coef[1] .- row; init = 0.0) for row in rows; init = 0.0)
    value, [da, 3 * sum(sum(abs2, row; init = 0.0) for row in rows; init = 0.0)]
end
# A row handed whole to a function of this module, and passed on by `|>`.
row_score(row, a) = a * sum(row)
@kernel scored_rows(coef::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    terms = plate(rows) do row
        row_score(row, coef[1]) + coef[2]
    end
    total::Float64 = sum(terms)
    return total
end
@kernel forwarded_rows(coef::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    terms = plate(rows) do row
        (row |> sum) * coef[1] + coef[2]
    end
    total::Float64 = sum(terms)
    return total
end

@testset "equal rows in separate arrays are one row" begin
    coef = [0.3, -0.7]
    distinct = [[0.2, -0.4], Float64[], [0.7], [1.0, 0.5, -0.3]]
    # Every row its own array: twelve rows, four distinct contents.
    rows = [copy(distinct[1 + mod(i, 4)]) for i in 1:12]
    before = deepcopy(rows)
    k = prepare(array_rows; bound = (; rows))
    @test grouped(k)
    @test sort(only(multiplicities(k))) == fill(3, 4)
    verify(k, coef, array_rows_oracle(coef, rows))
    @test rows == before
    # The program does not depend on how many rows repeat a content.
    longer = prepare(array_rows; bound = (; rows = [copy(r) for r in repeat(rows, 5)]))
    @test prepared_structure(code_expr(k)) == prepared_structure(code_expr(longer))
    verify(longer, coef, array_rows_oracle(coef, repeat(rows, 5)))
    # Signed zeros stay apart, as for scalar rows.
    zeros_apart = prepare(array_rows; bound = (; rows = [[0.0], [-0.0], [0.0], [-0.0]]))
    @test only(multiplicities(zeros_apart)) == [2, 2]
    # A function the cell hands the row to reads its contents, whatever its
    # module and however the row reaches it.
    reference = sum(coef[1] * sum(row; init = 0.0) + coef[2] for row in rows; init = 0.0)
    gradient = [sum(sum(row; init = 0.0) for row in rows; init = 0.0), Float64(length(rows))]
    for spec in (scored_rows, forwarded_rows)
        k = prepare(spec; bound = (; rows))
        @test grouped(k)
        @test sort(only(multiplicities(k))) == fill(3, 4)
        verify(k, coef, (reference, gradient))
    end
end

@testset "a grouped total reads requested fitted values at representative rows" begin
    cache = PreparationCache()
    coef = [0.1, 0.2]
    for order in ([1, 2, 1, 3, 2, 3], repeat([3, 3, 2, 1, 1, 2], 10))
        # Both x and y matter for grouping. Rebinding moves the first occurrence
        # of each pair without changing the instructions of the prepared call.
        x, y = [0., 1., 1.][order], [1., 1., 2.][order]
        mu = exp.(coef[1] .+ coef[2] .* x)
        total = sum(abs2, y .- mu)
        d = 2 .* (mu .- y) .* mu
        expected = [sum(d), dot(d, x)]
        plain = prepare!(cache, fitted_rows; bound = (; x, y), want = :total)
        @test length(only(multiplicities(plain))) == 3
        @test !any(op -> op === RK._readonly_gather, RK._kernel_ops(plain))
        verify(plain, coef, (total, expected))

        both = prepare!(cache, fitted_rows; bound = (; x, y), want = (:total, :mu))
        @test length(only(multiplicities(both))) == 3
        @test count(op -> op === RK._readonly_gather, RK._kernel_ops(both)) == 1
        @test !any(r -> any(v -> v.name == :grouped_x, r.outputs), both.plan.recipes)
        value, fitted = both(coef)
        @test value ≈ total
        @test fitted ≈ mu
        ad = prepare_ad(both, AutoEnzyme(; mode = Enzyme.Reverse), coef;
                        active = :coef, retain = (:mu,), native_forward_batch = false)
        g = similar(coef)
        v, _, retained = ad_value_gradient_and_retained!(ad, g, coef)
        @test v ≈ total
        @test retained.mu ≈ mu
        @test g ≈ expected
    end
end

@testset "requested fitted values are read where their step costs more than a read" begin
    cache = PreparationCache()
    coef = [0.1, 0.2]
    order = repeat([3, 3, 2, 1, 1, 2], 10)
    x, y = [0., 1., 1.][order], [1., 1., 2.][order]
    a, b = coef
    # The fitted value and its slopes by `a` and `b`, and whether the total reads it.
    for (kernel, fitted, by_a, by_b, read) in (
            (linear_rows, x -> a + b * x, x -> 1.0, x -> x, false),
            (constant_rows, x -> a + b * (sqrt(2) * x - log(70)), x -> 1.0, x -> sqrt(2) * x - log(70), false),
            (minus_rows, x -> -(a + b * x), x -> -1.0, x -> -x, false),
            (muladd_rows, x -> a + b * x, x -> 1.0, x -> x, false),
            (divided_rows, x -> (a + x) / b, x -> 1 / b, x -> -(a + x) / b^2, true),
            (shifted_rows, x -> a + exp(b * x), x -> 1.0, x -> x * exp(b * x), true))
        mu = fitted.(x)
        d = 2 .* (mu .- y)
        both = prepare!(cache, kernel; bound = (; x, y), want = (:total, :mu))
        @test length(only(multiplicities(both))) == 3
        @test count(op -> op === RK._readonly_gather, RK._kernel_ops(both)) == read
        # The column that a compact step starts from: `x`, or what binding has made of it.
        @test any(r -> any(v -> v.name in (:grouped_x, :grouped_mu_part1), r.outputs), both.plan.recipes) == !read
        value, own = both(coef)
        @test value ≈ sum(abs2, y .- mu) && own ≈ mu
        verify(prepare!(cache, kernel; bound = (; x, y), want = :total), coef,
               (sum(abs2, y .- mu), [dot(d, by_a.(x)), dot(d, by_b.(x))]))
    end
end

@testset "a computed row inherits its bound inputs' grouping" begin
    @test RK._cell_broadcast_wrapper(-, Vector{Float64})
    @test !RK._cell_broadcast_wrapper(reverse, Vector{Float64})
    cache = PreparationCache()
    coef = [0.2, -0.8]
    for n in (50, 500)
        x, y = Float64.(mod.(1:n, 5)), mod.(1:n, 2)
        intensity = exp.(coef[1] .+ coef[2] .* x)
        rate = exp.(-intensity)
        partials = -y .* intensity .* rate ./ (1 .+ rate)
        value = sum(y .* log1p.(rate))
        k = prepare!(cache, transformed_rows; bound = (; x, y))
        @test grouped(k)
        @test length(only(multiplicities(k))) == 10
        verify(k, coef, (value, [sum(partials), sum(partials .* x)]))
        both = prepare!(cache, transformed_rows; bound = (; x, y),
                        want = (:rate, :total))
        @test count(op -> op === RK._readonly_gather, RK._kernel_ops(both)) == 1
        @test !any(r -> any(v -> v.name == :grouped_location, r.outputs), both.plan.recipes)
        rr, v = both(coef)
        @test rr ≈ rate
        @test v ≈ value
    end
    # These dotted calls have an overload that reads other rows.
    x = [1., 1., 3., 1., 3., 3., 3.]
    y = [0, 0, 0, 1, 0, 1, 0]
    k = prepare!(cache, reversed_rows; bound = (; x, y))
    @test !grouped(k)
    g = Float64[sum(y), sum(y .* reverse(x))]
    verify(k, coef, (sum(coef .* g), g))
end

@testset "a grouped sum competes with the direct producer on each binding" begin
    cache = PreparationCache()
    program = plan(alternative_total)
    q = 0.5
    for (x, weighted) in ((repeat([3., 1., 2.], 10), true), (collect(1.:30), false),
                          (repeat([-1., 4.], 150), true), (Float64[], false))
        want = abs2.(x .+ q)
        @test prepare(program)(q, x) ≈ sum(want)
        for k in (prepare!(cache, alternative_total; bound = (; x)),
                  prepare(program; bound = program.have[2] => x))
            @test grouped(k) == weighted
            @test k(q) ≈ sum(want)
            @test !any(RK._grouped_sum_choice, k.plan.recipes)
        end
        query = prepare!(cache, alternative_total; bound = (; x), want = (:cells, :total))
        cells, total = query(q)
        @test cells ≈ want
        @test total ≈ sum(want)
    end
end

# One score per row under a log-sum-exp, and the same cell under a sum.
@kernel logsum_rows(coef::Vector{Float64}, x::Vector{Float64}, s::Vector{Float64}) = begin
    alpha::Float64 = coef[1]
    beta::Float64 = coef[2]
    scores = plate(alpha, beta, x, s) do a, b, z, o
        cell::Float64 = o - log1pexp(a + b * z)
        cell
    end
    total::Float64 = logsumexp(scores)
    return total
end
@kernel sum_rows(coef::Vector{Float64}, x::Vector{Float64}, s::Vector{Float64}) = begin
    alpha::Float64 = coef[1]
    beta::Float64 = coef[2]
    scores = plate(alpha, beta, x, s) do a, b, z, o
        cell::Float64 = o - log1pexp(a + b * z)
        cell
    end
    total::Float64 = sum(scores)
    return total
end

@testset "a log-sum-exp total weights fewer copies on larger plates" begin
    coef = [0.3, -0.7]
    function oracle(x, s)
        eta = coef[1] .+ coef[2] .* x
        cells = s .- log1pexp.(eta)
        total = logsumexp(cells)
        share = exp.(cells .- total)
        total, [-sum(share .* logistic.(eta)), -sum(share .* logistic.(eta) .* x)]
    end
    # `distinct` rows, each `pattern[i]` times in turn, in order or interleaved.
    function rows_of(distinct, pattern, interleave)
        rows = reduce(vcat, (fill(i, pattern[1 + mod(i - 1, length(pattern))]) for i in 1:distinct))
        interleave ? rows[sortperm([mod(7i, length(rows)) for i in eachindex(rows)])] : rows
    end
    # Each removed cell removes an exponential of the total, and the weighted
    # form costs a fixed amount per call: 200 rows over 160 distinct ones are
    # weighted, 40 over 32 are not, 40 over 27 are, and two rows per distinct
    # row are weighted at any size.
    for (distinct, pattern, interleave, weighted) in (
            (160, (1, 1, 1, 2), false, true), (160, (1, 1, 1, 2), true, true),
            (32, (1, 1, 1, 2), false, false), (27, (1, 2), true, true),
            (8, (1, 1, 1, 2), false, false), (5, (2,), true, true), (9, (1,), false, false))
        rows = rows_of(distinct, pattern, interleave)
        bx, bs = collect(range(-1.5, 2.0; length = distinct)), sin.(1:distinct)
        x, s = bx[rows], bs[rows]
        @test RK._logsum_weight_pays(length(rows), distinct) == weighted
        k = prepare(logsum_rows; bound = (; x, s))
        counts = multiplicities(k)
        @test length(counts) == weighted
        if weighted
            @test length(only(counts)) == distinct && sum(only(counts)) == length(rows)
            @test any(r -> r.op === RK._plate_repeated_logsumexp, k.plan.recipes) ||
                  any(op -> op === RK._plate_repeated_logsumexp, RK._kernel_ops(k))
        end
        verify(k, coef, oracle(x, s))
    end
    # The same cell under a sum has no such exponential to save: 200 rows
    # over 160 keep their loop, two rows per distinct row are weighted.
    rows = rows_of(160, (1, 1, 1, 2), false)
    bx, bs = collect(range(-1.5, 2.0; length = 160)), sin.(1:160)
    x, s = bx[rows], bs[rows]
    k = prepare(sum_rows; bound = (; x, s))
    @test !grouped(k) && isempty(multiplicities(k))
    @test k(coef) ≈ sum(s .- log1pexp.(coef[1] .+ coef[2] .* x)) rtol = 1e-12
    k = prepare(sum_rows; bound = (; x = [x; x], s = [s; s]))
    @test grouped(k) && sum(only(multiplicities(k))) == 2 * length(x)
end

@testset "duplicate cells: retained loops across data sizes" begin
    shapes = []
    for (distinct, copies) in ((4, 8), (40, 8), (400, 16))
        x = repeat(collect(range(-2, 2; length = distinct)), copies)
        y = repeat(Bool[isodd(i) for i in 1:distinct], copies)
        k = prepare(logit_rows; bound = (; x, y))
        @test grouped(k)
        @test length(only(multiplicities(k))) == distinct
        shape = prepared_structure(k.ast)
        @test shape.depth > 0
        push!(shapes, shape)
        verify(k, [0.3, -0.7], rows_oracle([0.3, -0.7], x, y))
    end
    @test all(==(first(shapes)), shapes)
end
end
