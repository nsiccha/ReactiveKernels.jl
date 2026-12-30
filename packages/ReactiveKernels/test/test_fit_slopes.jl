# The sum of squares that a stored least-squares fit gives for a coefficient each on
# its own: the value to the bit, and every slope that Enzyme takes of it beside exact
# ones. Registered Enzyme can lose products of a loop over a triangle without an error
# (`benchmark/repro_enzyme_triangle_of_known_length.jl`); this file has to notice it, so
# the suite runs it without forced bounds checks, as a user's program runs.
module FitSlopesTests
using ReactiveKernels, Test
import Enzyme
using MutatingFunctions
using DifferentiationInterface: AutoEnzyme
using StaticArrays: SVector
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
const RK = ReactiveKernels

# The slopes of `rss0 + ‖R (θ - hi - lo)[perm]‖²` by each number of `θ`, and the value.
function exact(s, θ)
    k, p = s.k, s.perm[1, :]
    R = [r <= c ? big(s.factor[1, r, c]) : big(0.0) for r in 1:k, c in 1:k]
    d = [big(θ[j]) - big(s.hi[1, j]) - big(s.lo[1, j]) for j in p]
    g = zeros(BigFloat, k)
    for (c, x) in enumerate(2 .* (R' * (R * d)))
        g[p[c]] += x
    end
    s.rss0 + sum(abs2, R * d), g
end
# Each slope by itself, a zero and a `NaN` too: how far it may be off goes by what is added up in it.
function right(got, s, θ)
    k, p = s.k, s.perm[1, :]
    _, g = exact(s, θ)
    added = zeros(k)
    for r in 1:k
        u = sum(abs(s.factor[1, r, c]) * abs(Float64(big(θ[p[c]]) - s.hi[1, p[c]] - s.lo[1, p[c]])) for c in r:k)
        for c in r:k
            added[p[c]] += 2 * abs(s.factor[1, r, c]) * u
        end
    end
    length(got) == k && all(j -> isfinite(got[j]) && abs(got[j] - g[j]) <= 1e-13 * k * added[j], 1:k)
end
slopes(f, s, θ) = collect(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active,
    Enzyme.Const(s), Enzyme.Active(θ))[1][2])
apart(s, θ) = RK._ls_rss_dense(s, θ)
bytes(s, x) = (apart(s, x); @allocated apart(s, x))
# As it was written before: each entry of the triangle walks through the coefficients.
walked(s, θ) = s.rss0 + RK._ls_block_norm(s, 1, j -> RK._ls_dense_entry(θ, j))

# A number with a slope beside it, as forward differentiation carries it.
struct Dual <: Real
    value::Float64
    slope::Float64
end
Base.:-(a::Dual, b::Float64) = Dual(a.value - b, a.slope)
Base.:+(a::Dual, b::Dual) = Dual(a.value + b.value, a.slope + b.slope)
Base.:+(a::Dual, b::Float64) = Dual(a.value + b, a.slope)
Base.:+(a::Float64, b::Dual) = Dual(a + b.value, b.slope)
Base.:*(a::Dual, b::Dual) = Dual(a.value * b.value, a.slope * b.value + a.value * b.slope)
Base.:*(a::Float64, b::Dual) = Dual(a * b.value, a * b.slope)

design(k, n = 60 + 4k) = [j == 1 ? 1.0 : (0.2 + j) * cos((0.3 + 0.37j) * i + j) for i in 1:n, j in 1:k]
response(n, l = 1) = [0.3 + sin((1.7 + 0.2l) * i) for i in 1:n]
fit(k) = (X = design(k); RK._ls_statistics_dense(X, response(size(X, 1))))
point(k) = ntuple(j -> 0.41 - 0.17j + 0.013j^2, k)
# The same numbers with places of our own.
placed(s, p) = RK._LSStatistics(s.k, 1, s.factor, reshape(collect(p), 1, s.k), s.hi, s.lo, Int[], s.rss0, s.rows, true)

# What Enzyme loses shows at single lengths, with right ones on both sides of them. So every
# length up to `EVERY` is tested, for each way in which a kernel gives the coefficients:
# numbers, a vector written out, a number beside one, a vector whose type has its length.
const EVERY = 32
written(s, θ) = RK._ls_rss_dense(s, ([θ...],))
beside(s, θ) = RK._ls_rss_dense(s, (first(θ), [Base.tail(θ)...]))
static(s, θ) = RK._ls_rss_dense(s, (SVector(θ),))
# The fit's own order of the columns, others, and one in which places repeat.
function orders(s)
    k = s.k
    k == 2 && return [[1, 2], [2, 1], [1, 1], [2, 2]]
    unique([s.perm[1, :], collect(1:k), collect(k:-1:1), collect(circshift(1:k, 1)), mod1.(1:k, 2)])
end
@testset "each slope of a fit, $k coefficients" for k in 1:EVERY
    s, θ = fit(k), point(k)
    @test s.usable
    k in 3:12 && @test s.perm[1, :] != 1:k
    @test Float64(exact(s, θ)[1]) ≈ apart(s, θ) rtol = 1e-12
    @testset "places $p" for p in orders(s)
        t = placed(s, p)
        @testset "$f" for f in (k == 1 ? (apart, written, static) : (apart, written, static, beside))
            @test f(t, θ) === walked(t, θ)
            @test right(slopes(f, t, θ), t, θ)
        end
        g = zeros(k)
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const((s, q) -> RK._ls_rss_dense(s, (q,))), Enzyme.Active,
            Enzyme.Const(t), Enzyme.Duplicated([θ...], g))
        @test right(g, t, θ)
    end
    # Some coefficients at the fit itself: their distance is a rounding error or zero.
    at = ntuple(j -> isodd(j) ? s.hi[1, j] : θ[j], k)
    @test apart(s, at) === walked(s, at) && right(slopes(apart, s, at), s, at)
end

# With reversed columns and ones in the upper triangle, row r adds the first
# k+1-r numbers. Coefficient j contributes to every prefix of length at least j.
@testset "permuted distances, $k coefficients" for k in (18, 33, 40, 41, 44, 48, 63, 64, 79, 80, 101)
    R = [Float64(r <= c) for _ in 1:1, r in 1:k, c in 1:k]
    p = reshape(collect(k:-1:1), 1, k)
    s = RK._LSStatistics(k, 1, R, p, zeros(1, k), zeros(1, k), Int[], 0.0, 4096, true)
    q = ntuple(j -> j / 128, k)
    value = sum(n -> (n * (n + 1) / 256)^2, 1:k)
    expected = [(k * (k + 1) * (k + 2) - (j - 1) * j * (j + 1)) / 384 for j in 1:k]
    repaired = isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:float_stack_slot)
    for x in (q, Float32.(q))
        @test apart(s, x) === walked(s, x) === value
        bytes(s, x)
        @test bytes(s, x) == 0
        if k >= 64 && v"1.12-" <= VERSION < v"1.13-" && !repaired
            # Enzyme snag julia-1-12-rever-29197a99. Check the refusal on the
            # reproducer that silently returned 22 zero slopes in both types.
            if k == 101
                @test_throws "float_stack_slot" slopes(RK._ls_rss_dense, s, x)
            end
        else
            @test slopes(RK._ls_rss_dense, s, x) == expected
        end
    end
end

# The bits for other numbers too, below and above the largest triangle that is written out,
# and for every size of the last group of rows.
@testset "the value to the bit, $k coefficients" for k in
        (1:12..., RK._LS_WRITTEN_OUT, RK._LS_WRITTEN_OUT + 1, 24, (RK._LS_LOOP_EACH_ROW .+ (0:RK._LS_ROW_GROUP))...)
    s, θ = fit(k), point(k)
    for p in orders(s)
        t = placed(s, p)
        for x in (Float32.(θ), ntuple(identity, k), ntuple(j -> isodd(j) ? θ[j] : j, k), big.(θ),
                  ntuple(j -> Dual(θ[j], 0.3j - 1), k), ntuple(j -> isodd(j) ? θ[j] : Dual(θ[j], 0.5j), k))
            @test apart(t, x) === walked(t, x) || x isa Tuple{Vararg{BigFloat}} && apart(t, x) == walked(t, x)
        end
    end
    @test_throws DimensionMismatch apart(s, (θ..., 1.0))
    k > 1 && @test_throws DimensionMismatch apart(s, Base.tail(θ))
end

@testset "a coefficient that stands in two columns" begin
    pair(s, x) = RK._ls_rss_dense(s, (x[1], x[1]))
    two = fit(2)
    for p in ([1, 2], [2, 1])
        t = placed(two, p)
        @test pair(t, (0.3,)) === walked(t, (0.3, 0.3))
        @test only(slopes(pair, t, (0.3,))) ≈ Float64(sum(exact(t, (0.3, 0.3))[2])) rtol = 1e-12
    end
    twice(s, x) = RK._ls_rss_dense(s, (x[1], x[2], x[1], x[3], x[2]))
    s, x = fit(5), (0.3, -0.7, 1.1)
    g = exact(s, (x[1], x[2], x[1], x[3], x[2]))[2]
    got = slopes(twice, s, x)
    @testset "coefficient $j" for (j, w) in enumerate((g[1] + g[3], g[2] + g[5], g[4]))
        @test got[j] ≈ Float64(w) rtol = 1e-12
    end
end

@testset "no bytes in a call" begin
    for k in (1, 2, 4, 8, RK._LS_WRITTEN_OUT + 1)
        s, θ = fit(k), point(k)
        bytes(s, θ)
        @test bytes(s, θ) == 0
        mixed = ntuple(j -> isodd(j) ? θ[j] : Dual(θ[j], 1.0), k)
        before(s, x) = (walked(s, x); @allocated walked(s, x))
        bytes(s, mixed); before(s, mixed)
        @test bytes(s, mixed) <= before(s, mixed)
    end
end

@testset "a fit that is not usable gives NaN" begin
    @test isnan(apart(RK._ls_unusable(4, 1, Int[], 10), point(4)))
end

# Whether the stored fit gives the kernel's value, and not its rows: with twice the
# weights in it, the value is another.
fits(s::RK._LSStatistics) = (s,)
fits(s::RK._LSMixedStatistics) = (s.shared,)
fits(s::RK._LSMixedBlockStatistics) = (s.shared, s.grouped)
fits(s::RK._LSWeightedStatistics) = fits(s.fit)
fits(_) = ()
function from_fit(p, q)
    found = [s.factor for c in p.constants for s in fits(c)]
    before = p(q)
    foreach(R -> R .*= 2, found)
    after = p(q)
    foreach(R -> R ./= 2, found)
    before != after && p(q) === before
end

# Whole kernels: densities over one mean, the rows added up in `BigFloat` beside them.
# The coefficients are numbers of their own (`apart`), one vector (`vector`), a vector
# written out in the kernel (`written`), or a number beside a vector (`beside`).
function kernel(k, sums, spelling)
    xs = join(("x$j" for j in 1:k), ", ")
    head = string("@kernel fitted(", join(("x$j::Vector{Float64}" for j in 1:k), ", "), ", ",
        join(("y$i::Vector{Float64}" for i in 1:sums), ", "), ", q::Vector{Float64}) = begin\n")
    numbers(js) = join("    a$j::Float64 = q[$j]\n" for j in js)
    names = spelling === :vector ? "    X = hcat($xs)\n    b = q[1:$k]\n    mu = X * b\n" :
        spelling === :written ? string(numbers(1:k), "    X = hcat($xs)\n    b = [", join(("a$j" for j in 1:k), ", "), "]\n    mu = X * b\n") :
        spelling === :beside ? string(numbers(1:1), "    X = hcat(", join(("x$j" for j in 2:k), ", "), ")\n    b = q[2:$k]\n    mu = a1 .* x1 .+ X * b\n") :
        string(numbers(1:k), "    mu = ", join(("a$j .* x$j" for j in 1:k), " .+ "), "\n")
    # The scales stand before the mean: where the mean is a sum of columns, a density whose scale is
    # computed after it takes its rows.
    scales = join("    s$i::Float64 = q[$(k + i)]\n" for i in 1:sums)
    laws = join("    p$i = plate(y$i, mu, s$i) do y, m, s; normal(m, s).logpdf(y); end\n" for i in 1:sums)
    Core.eval(@__MODULE__, Meta.parse(string(head, scales, names, laws, "    total::Float64 = ", join(("sum(p$i)" for i in 1:sums), " + "), "\nend")))
end
# With them the size of what each slope adds up, by which it is judged.
function rows(X, ys, q)
    k = size(X, 2)
    value, g, added = big(0.0), zeros(BigFloat, length(q)), zeros(length(q))
    for (i, y) in enumerate(ys)
        r, s = big.(y) .- big.(X) * big.(q[1:k]), big(q[k + i])
        value -= sum(abs2, r) / 2s^2 + length(y) * (log(s) + log(2big(pi)) / 2)
        g[1:k] .+= big.(X)' * r ./ s^2
        g[k + i] = sum(abs2, r) / s^3 - length(y) / s
        added[1:k] .+= Float64.(abs.(X)' * abs.(r) ./ s^2)
        added[k + i] = Float64(sum(x -> abs(x^2 / s^3 - 1 / s), r))
    end
    value, g, added
end

@testset "slopes of $sums densities over one mean, $k coefficients, $spelling" for (k, sums, spelling) in
        (((k, 1, :apart) for k in 1:8)..., ((k, 2, :apart) for k in 4:6)..., ((k, 1, :written) for k in 3:7)...,
         (4, 1, :vector), (6, 1, :vector), (4, 1, :beside), (5, 1, :beside), (6, 1, :beside))
    n = 2_000
    X, ys = design(k, n), [response(n, l) for l in 1:sums]
    q = [collect(point(k)); [0.6 + 0.35l for l in 1:sums]]
    bound = NamedTuple{(ntuple(j -> Symbol(:x, j), k)..., ntuple(i -> Symbol(:y, i), sums)...)}((collect.(eachcol(X))..., ys...))
    f = Base.invokelatest(kernel, k, sums, spelling)
    value, g, added = rows(X, ys, q)
    for make in (() -> prepare(f; bound), () -> prepare_nonallocating(f, q; bound))
        p = Base.invokelatest(make)
        # Two densities over one mean take their rows. A change that gives them the fit changes this line.
        @test Base.invokelatest(from_fit, p, q) == (sums == 1)
        ad = prepare_ad(p, AutoEnzyme(; mode = Enzyme.Reverse), q; active = :q)
        h = fill(NaN, length(q))
        v = first(Base.invokelatest(ad_value_and_gradient!, ad, h, q))
        @test v ≈ Float64(value) rtol = 1e-12
        @test all(j -> isfinite(h[j]) && abs(h[j] - g[j]) <= 1e-11 * added[j], eachindex(h))
    end
end

# Coefficients that rows gather by a bound index, `local_terms` of them, beside `shared` ones for all rows.
function gathered_kernel(local_terms, shared, groups)
    terms = [["b$j[g]" * (j == 1 ? "" : " .* x$j") for j in 1:local_terms]; ["a$j .* z$j" for j in 1:shared]]
    Core.eval(@__MODULE__, Meta.parse(string("@kernel gathered(g::Vector{Int}, ",
        join(("x$j::Vector{Float64}, " for j in 1:local_terms)), join(("z$j::Vector{Float64}, " for j in 1:shared)),
        "y::Vector{Float64}, q::Vector{Float64}) = begin\n",
        join("    b$j = q[$((j - 1) * groups + 1):$(j * groups)]\n" for j in 1:local_terms),
        join("    a$j::Float64 = q[$(local_terms * groups + j)]\n" for j in 1:shared),
        "    s::Float64 = q[$(local_terms * groups + shared + 1)]\n    mu = ", join(terms, " .+ "),
        "\n    p = plate(y, mu, s) do y, m, s; normal(m, s).logpdf(y); end\n    total::Float64 = sum(p)\nend")))
end

@testset "slopes with $local_terms gathered and $shared shared coefficients" for (local_terms, shared) in
        ((1, 0), (4, 0), (6, 0), (1, 4), (2, 5), (3, 2), (4, 4), (5, 1), (6, 3), (7, 1), (8, 2), (9, 1), (10, 1))
    n, groups = 3_000, 7
    g = [mod1(5i, groups) for i in 1:n]
    xs = [j == 1 ? ones(n) : [cos((0.3 + 0.29j) * i + j) for i in 1:n] for j in 1:local_terms]
    zs = [[sin((0.7 + 0.31j) * i + j) for i in 1:n] for j in 1:shared]
    X = zeros(n, local_terms * groups + shared)
    for i in 1:n, j in 1:local_terms
        X[i, (j - 1) * groups + g[i]] = xs[j][i]
    end
    for j in 1:shared
        X[:, local_terms * groups + j] = zs[j]
    end
    k, y = size(X, 2), response(n)
    q = [[0.4 * sin(1.1j) for j in 1:k]; 0.8]
    names = (:g, ntuple(j -> Symbol(:x, j), local_terms)..., ntuple(j -> Symbol(:z, j), shared)..., :y)
    f = Base.invokelatest(gathered_kernel, local_terms, shared, groups)
    p = Base.invokelatest(() -> prepare(f; bound = NamedTuple{names}((g, xs..., zs..., y))))
    @test Base.invokelatest(from_fit, p, q)
    value, right_slopes, added = rows(X, (y,), q)
    ad, h = prepare_ad(p, AutoEnzyme(; mode = Enzyme.Reverse), q; active = :q), fill(NaN, k + 1)
    v = first(Base.invokelatest(ad_value_and_gradient!, ad, h, q))
    @test v ≈ Float64(value) rtol = 1e-12
    @test all(j -> isfinite(h[j]) && abs(h[j] - right_slopes[j]) <= 1e-11 * added[j], eachindex(h))
end
end
