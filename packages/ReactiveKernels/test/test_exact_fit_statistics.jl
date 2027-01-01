# Bound least-squares statistics of data that the model meets exactly or almost
# exactly, at scales down to exp(-300). A call divides the kept sum of squares
# by the square of the scale, so an error of the kept centre that no ordinary
# scale shows is a wrong density at a small one (todo `0xr7nr0`). The reference
# is the density of the stored inputs in 1200 bits, not the authored rows:
# beside an exact fit the rows' own rounding can be the larger error.
module ExactFitStatisticsTests
using ReactiveKernels, LinearAlgebra, SparseArrays, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme, MutatingFunctions
using ReactiveKernels: prepare, prepare_ad, prepare_nonallocating, ad_value_and_gradient!
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
const RK = ReactiveKernels
const V, M = Vector{Float64}, Matrix{Float64}

@kernel exact_line(q::V, s::Float64, y::V, x::V) = begin
    a::Float64 = q[1]
    b::Float64 = q[2]
    mu = a .+ b .* x
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_row_scales(q::V, s::Float64, y::V, x::V, w::V) = begin
    a::Float64 = q[1]
    b::Float64 = q[2]
    mu = a .+ b .* x
    scales = s .* w
    cells = plate(y, mu, scales) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_matrix(q::V, s::Float64, y::V, X::M) = begin
    mu::V = X * q
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_levels(q::V, s::Float64, y::V, g::Vector{Int}) = begin
    mu = q[g]
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_slopes(q::V, r::V, s::Float64, y::V, x::V, g::Vector{Int}) = begin
    mu = q[g] .+ r[g] .* x
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_mixed(q::V, r::V, s::Float64, y::V, X::M, g::Vector{Int}) = begin
    eta::V = X * q
    mu = eta .+ r[g]
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_mixed_slopes(q::V, r::V, t::V, s::Float64, y::V, X::M, x::V, g::Vector{Int}) = begin
    eta::V = X * q
    mu = eta .+ r[g] .+ t[g] .* x
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end

const N = 440
const x = Float64.(mod.(7 .* (1:N), 101))
const z = Float64.(mod.(3 .* (1:N), 17))
const g = mod1.(1:N, 11)
const w = exp2.(mod.(1:N, 5) .- 2.0)
const levels = Float64.(mod.(5 .* (1:11), 13)) ./ 8
const THIRD = 1 / 3
keeps(f) = occursin(r"least_squares|weighted_statistics", string(code_expr(f)))
# The density of the stored inputs, `mean(i)` in `BigFloat`.
reference(mean, y, s, w = ones(N)) = setprecision(BigFloat, 1200) do
    Float64(sum(-log(2 * big(pi)) / 2 - log(big(s) * w[i]) -
        ((big(y[i]) - mean(i)) / (big(s) * w[i]))^2 / 2 for i in 1:N))
end
error_of(value, right) = abs(value - right) / max(abs(right), 1.0)

function cases(change)
    B = big
    line = [3.0, 2.0]
    coefficients = [10.0, 0.5, 0.125]
    X, X2 = [ones(N) x z], [x z]
    slopes = reverse(levels)
    shared = [0.5, 0.125]
    y1, y2 = change(3 .+ 2 .* x), change(X * coefficients)
    y3, y4 = change(levels[g]), change(levels[g] .+ slopes[g] .* x)
    y5 = change(X2 * shared .+ levels[g])
    y6 = change(0.125 .* z .+ levels[g] .+ slopes[g] .* x)
    at1 = i -> B(3.0) + B(2.0) * x[i]
    (("line", exact_line, (line,), (; y = y1, x), at1, ones(N)),
     ("row scales", exact_row_scales, (line,), (; y = y1, x, w), at1, w),
     ("matrix", exact_matrix, (coefficients,), (; y = y2, X),
      i -> sum(B(X[i, c]) * B(coefficients[c]) for c in 1:3), ones(N)),
     ("levels", exact_levels, (levels,), (; y = y3, g), i -> B(levels[g[i]]), ones(N)),
     ("levels with slopes", exact_slopes, (levels, slopes), (; y = y4, x, g),
      i -> B(levels[g[i]]) + B(slopes[g[i]]) * x[i], ones(N)),
     ("matrix and levels", exact_mixed, (shared, levels), (; y = y5, X = X2, g),
      i -> B(shared[1]) * x[i] + B(shared[2]) * z[i] + B(levels[g[i]]), ones(N)),
     ("matrix, levels and slopes", exact_mixed_slopes, ([0.125], levels, slopes),
      (; y = y6, X = reshape(z, :, 1), x, g),
      i -> B(0.125) * z[i] + B(levels[g[i]]) + B(slopes[g[i]]) * x[i], ones(N)))
end
one_moved(y) = (y = copy(y); y[77] = nextfloat(y[77]); y)
all_moved(y) = [isodd(i) ? nextfloat(v) : v for (i, v) in enumerate(y)]

@testset "$(name), $(what)" for (what, change) in (("met exactly", identity),
            ("one response moved by one unit", one_moved), ("every other moved", all_moved),
            ("noise of 1e-9", y -> y .+ 1e-9 .* sin.(1:N)), ("ordinary noise", y -> y .+ 5 .* sin.(1:N))),
        (name, kernel, live, bound, mean, weights) in cases(change)
    f = prepare(kernel; bound)
    rows = prepare(kernel; bound, bound_statistics = false)
    @test keeps(f)
    @test !keeps(rows)
    for log_s in (0, -20, -28, -36, -60, -100, -130, -140, -200, -300)
        s = exp(float(log_s))
        right = reference(mean, bound.y, s, weights)
        isfinite(right) || continue
        value = f(live..., s)
        @test error_of(value, right) <= max(4 * error_of(rows(live..., s), right), 1e-11)
        what == "met exactly" && @test value ≈ rows(live..., s) rtol = 1e-12
    end
end

# Coefficients that no `Float64` holds, a coefficient that is exactly 0, and
# responses that are the model's own rounded values. In the last, the rows
# cancel to 0 while the stored inputs have a residual: the reference keeps it.
@testset "$(name)" for (name, kernel, live, bound, mean) in (
        ("thirds on a line", exact_line, ([0.0, THIRD],), (; y = copy(x), x = 3 .* x), i -> big(THIRD) * 3x[i]),
        ("thirds in a matrix", exact_matrix, ([0.0, THIRD, 0.0],), (; y = copy(x), X = [ones(N) 3x z]), i -> big(THIRD) * 3x[i]),
        ("thirds beside levels", exact_mixed, ([THIRD, 0.0], levels), (; y = x .+ levels[g], X = [3x z], g),
         i -> big(THIRD) * 3x[i] + big(levels[g[i]])),
        ("a coefficient of 0", exact_line, ([0.1, 0.0],), (; y = fill(0.1, N), x), i -> big(0.1)),
        ("a coefficient of 0 beside levels", exact_mixed, ([0.5, 0.0], levels), (; y = 0.5 .* x .+ levels[g], X = [x z], g),
         i -> big(0.5) * x[i] + big(levels[g[i]])),
        ("rounded values on a line", exact_line, ([0.1, 0.7],), (; y = 0.1 .+ 0.7 .* x, x), i -> big(0.1) + big(0.7) * x[i]),
        ("rounded values beside levels", exact_mixed, ([0.7, 0.3], 0.1 .* (1:11)),
         (; y = 0.7 .* x .+ 0.3 .* z .+ (0.1 .* (1:11))[g], X = [x z], g), i -> big(0.7) * x[i] + big(0.3) * z[i] + big((0.1 .* (1:11))[g[i]])))
    live = map(v -> convert(V, v), live)
    f = prepare(kernel; bound)
    rows = prepare(kernel; bound, bound_statistics = false)
    # The best coefficients of the thirds are no `Float64`: a call keeps a
    # distance from them, and that is enough for the fit to stay.
    name == "thirds on a line" && @test RK._ls_statistics_dense([ones(N) 3x], x).usable
    name == "thirds in a matrix" && @test RK._ls_statistics_dense([ones(N) 3x z], x).usable
    for log_s in (0, -20, -28, -36, -60, -100, -140, -200, -300)
        s = exp(float(log_s))
        right = reference(mean, bound.y, s)
        isfinite(right) || continue
        # Here the fit is the nearer side and has to stay so: the rows cancel.
        @test error_of(f(live..., s), right) <= 1e-11
    end
    # On a line the order of the rows' rounding is fixed, so they cancel there.
    s = exp(-60.0)
    name in ("thirds on a line", "rounded values on a line") &&
        @test error_of(rows(live..., s), reference(mean, bound.y, s)) > 0.5
end

# Rows whose residual is lost in a sum of pairs: the fifth row's response is
# 2^-110 where its prediction is exactly 0. The first set would pass for an
# exact fit; in the second the sixth row has a residual that is seen.
@testset "a residual below the pairs, $(label)" for (label, sixth) in (("alone", false), ("beside one that is seen", true))
    r = 2.0^-55
    X = [Matrix{Float64}(I, 4, 4); 1.0 r -r -1.0]
    y = [1.0, 1.0, 1.0, 1.0, r * r]
    if sixth
        X, y = [X; zeros(1, 4)], [y; r * r]
    end
    X, y = repeat(X, 88), repeat(y, 88)
    @test !RK._ls_statistics_dense(X, y).usable
    f = prepare(exact_matrix; bound = (; y, X))
    rows = prepare(exact_matrix; bound = (; y, X), bound_statistics = false)
    for s in (1.0, 2.0^-55, 2.0^-115, 2.0^-130)
        right = setprecision(BigFloat, 4400) do
            Float64(sum(-log(2 * big(pi)) / 2 - log(big(s)) -
                ((big(y[i]) - sum(big, X[i, :])) / big(s))^2 / 2 for i in eachindex(y)))
        end
        @test error_of(f(ones(4), s), right) <= 1e-11
        @test error_of(rows(ones(4), s), right) <= 1e-11
    end
end

# Groups 13 and 26 have level 0 and a row with `x = 0`: that row has only zeros.
@testset "a row of zeros, 4340 rows in 31 groups" begin
    g = mod1.(1:4340, 31)
    x = Float64.(mod.(7 .* (1:4340), 101))
    levels = mod.(5 .* (1:31), 13) ./ 8
    slopes = reverse(levels)
    y = levels[g] .+ slopes[g] .* x
    @test any(i -> iszero(levels[g[i]]) && iszero(x[i]), 1:4340)
    fit = RK._ls_statistics_grouped(g, (ones(4340), x), y)
    @test fit.usable && fit.rss0 == 0
    @test RK._ls_rss_grouped(fit, (levels, slopes)) == 0
end

# One row in five leaves a residual whose square is no `Float64`. The value hardly
# shows it, but the slopes do.
@testset "a residual too small to square, terms near 2^$(power)" for power in (0, -450)
    t = 2.0^power
    r = 2.0^-55
    X = repeat([1.0 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1; 1 r -r -1], 88)
    y = t .* repeat([1.0, 1.0, 1.0, 1.0, r^2], 88)
    @test !RK._ls_statistics_dense(X, y).usable
end

@testset "a matrix and groups, terms near 2^$(power), columns near 2^$(columns)" for (power, columns) in ((0, 0), (-500, 0), (0, -600))
    g = mod1.(1:440, 11)
    x = Float64.(mod.(7 .* (1:440), 101))
    z = Float64.(mod.(3 .* (1:440), 17))
    levels = mod.(5 .* (1:11), 13) ./ 8
    y = 2.0^power .* (0.5 .* x .+ 0.125 .* z .+ levels[g])
    moved = copy(y)
    moved[77] = nextfloat(moved[77])
    X = 2.0^columns .* [x z]
    fit(b) = RK._ls_statistics_mixed(g, ones(440), X, b, nothing)
    if power == columns == 0
        @test fit(y).usable
        @test fit(moved).usable
    else
        @test !fit(moved).usable
    end
    @test !fit(y).usable || fit(y).shared.rss0 == 0
end

# The low part of this centre is so small that its square is no `Float64`.
@testset "a column of large numbers, 2^$(power)" for power in (0, 485)
    u = Float64.(mod.(7 .* (1:44), 101))
    X = reshape(3 .* u .* 2.0^power, :, 1)
    fit = RK._ls_statistics_dense(X, u)
    @test fit.usable
    q = 2.0^-power / 3
    right = Float64(sum(abs2, Rational{BigInt}.(u) .- Rational{BigInt}.(X[:, 1]) .* Rational{BigInt}(q)))
    @test RK._ls_rss_dense(fit, (q,)) ≈ right rtol = 1e-11
end

@testset "whole numbers on a line, $(n) rows" for n in (434, 4340)
    u = Float64.(mod.(7 .* (1:n), 101))
    f = prepare(exact_line; bound = (; y = 3 .+ 2 .* u, x = u))
    for s in (1.0, 1e-20, 1e-60, 1e-100, 1e-140, 1e-200, 1e-300)
        @test error_of(f([3.0, 2.0], s), Float64(-n * (log(big(s)) + log(2 * big(pi)) / 2))) <= 1e-12
    end
end

# One prepared program, bound again: exact data, data with a residual, a
# constant column (no independent columns), and exact data once more.
@testset "binding again" begin
    X = [ones(N) x z]
    coefficients = [10.0, 0.5, 0.125]
    y = X * coefficients
    s = exp(-140.0)
    for (y, X) in ((y, X), (y .+ sin.(1:N), X), (y, [ones(N) fill(2.0, N) z]), (y, X), (2 .* y, 2 .* X))
        f = prepare(exact_matrix; bound = (; y, X))
        right = reference(i -> sum(big(X[i, c]) * big(coefficients[c]) for c in 1:3), y, s)
        @test error_of(f(coefficients, s), right) <= 1e-11
    end
end

const backend = AutoEnzyme(; mode = Enzyme.Reverse)
@testset "slopes under Enzyme, $(name)" for (name, kernel, live, bound) in (
        ("line", exact_line, [3.0, 2.0], (; y = 3 .+ 2 .* x, x)),
        ("matrix", exact_matrix, [10.0, 0.5, 0.125], (; y = [ones(N) x z] * [10.0, 0.5, 0.125], X = [ones(N) x z])))
    f = prepare(kernel; bound)
    rows = prepare(kernel; bound, bound_statistics = false)
    ads = map(k -> prepare_ad(k, backend, live, 1.0; active = :q), (f, rows))
    X = haskey(bound, :X) ? bound.X : [ones(N) bound.x]
    for log_s in (0, -60, -140), moved in (0.0, 2.0^-30)
        q = copy(live)
        q[2] += moved
        s = exp(float(log_s))
        # Each slope and the sum of the magnitudes of its terms.
        terms = setprecision(BigFloat, 1200) do
            rest = [big(bound.y[i]) - sum(big(X[i, c]) * big(q[c]) for c in eachindex(q)) for i in 1:N]
            [(Float64(sum(rest .* X[:, c]) / big(s)^2), Float64(sum(abs, rest .* X[:, c]) / big(s)^2)) for c in eachindex(q)]
        end
        (value, slopes), (row_value, _) = map(ads) do ad
            buffer = similar(q)
            v, _ = ad_value_and_gradient!(ad, buffer, q, s)
            v, buffer
        end
        @test value ≈ row_value rtol = 1e-11
        @test all(abs(slopes[c] - terms[c][1]) <= 1e-12 * terms[c][2] for c in eachindex(q))
    end
end

# Data met exactly give a kept sum of exactly 0. A call uses it where binding proved that the
# coefficients of the centre meet every row of the stored inputs. The authored rows can round
# there: `(z + 1) - x` loses a `z` of 2^-60. Any other call that cannot use its sum adds up the
# rows as the kernel writes them. It once added up rows formed from the fit's terms, in their
# order, which loses that `z` where `z + (1 - x)` keeps it.
@kernel exact_brackets(t::V, q::V, r::V, s::Float64, y::V, x::V, z::V, g::Vector{Int}) = begin
    mu = t[g] .* z .+ (q[g] .+ r[g] .* x)
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_from_left(t::V, q::V, r::V, s::Float64, y::V, x::V, z::V, g::Vector{Int}) = begin
    mu = (t[g] .* z .+ q[g]) .+ r[g] .* x
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
# Both means in front of both plates: one region.
@kernel exact_two(t::V, q::V, r::V, s::Float64, u::Float64, y::V, x::V, z::V, g::Vector{Int}) = begin
    mu = t[g] .* z .+ (q[g] .+ r[g] .* x)
    nu = (q[g] .+ r[g] .* x) .+ t[g] .* z
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    others = plate(y, nu, u) do y, m, u
        normal(m, u).logpdf(y)
    end
    total::Float64 = sum(cells) + sum(others)
end
# The rows of `nu` lose a small `z`, those of `mu` do not.
@kernel exact_two_orders(t::V, q::V, r::V, s::Float64, u::Float64, y::V, x::V, z::V, g::Vector{Int}) = begin
    mu = (q[g] .+ r[g] .* x) .+ t[g] .* z
    nu = (t[g] .* z .+ q[g]) .+ r[g] .* x
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    others = plate(y, nu, u) do y, m, u
        normal(m, u).logpdf(y)
    end
    total::Float64 = sum(cells) + sum(others)
end
@kernel exact_branch(t::V, q::V, r::V, s::Float64, y::V, x::V, z::V, g::Vector{Int}) = begin
    mu = t[g] .* z .+ (q[g] .+ r[g] .* x)
    cells = plate(y, mu) do y, m
        s > 0.0 ? normal(m, s).logpdf(y) : -Inf
    end
    total::Float64 = sum(cells)
end
@kernel exact_shared_brackets(t::V, q::V, r::V, s::Float64, y::V, x::V, X::M, g::Vector{Int}) = begin
    eta::V = X * t
    mu = eta .+ (q[g] .+ r[g] .* x)
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_offset(t::V, q::V, r::V, s::Float64, y::V, x::V, z::V, o::V, g::Vector{Int}) = begin
    mu = ((t[g] .* z .+ q[g]) .+ r[g] .* x) .+ o
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_level_offset(q::V, s::Float64, y::V, o::V, g::Vector{Int}) = begin
    mu = q[g] .+ o
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_multiples(q::V, r::V, s::Float64, y::V, X::M, l::V, g::Vector{Int}) = begin
    eta::V = X * q
    mu = eta .+ r[g] .* l
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
# Whole numbers as coefficients: their products are exact in `Int`, and the offset makes the mean `Float64`.
@kernel exact_whole(q::Vector{Int}, s::Float64, y::V, X::Matrix{Int}, o::V) = begin
    mu = (X * q) .+ o
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_whole_levels(q::Vector{Int}, r::Vector{Int}, s::Float64, y::V, x::Vector{Int}, o::V, g::Vector{Int}) = begin
    mu = (q[g] .+ r[g] .* x) .+ o
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@kernel exact_design(q::V, s::Float64, y::V, X) = begin
    mu = X * q
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
# A design known by its products alone.
struct ExactOperator <: AbstractMatrix{Float64}
    X::M
end
Base.size(A::ExactOperator) = size(A.X)
Base.getindex(::ExactOperator, ::Int, ::Int) = error("entrywise read of an operator")
Base.:*(A::ExactOperator, v::V) = A.X * v
LinearAlgebra.mul!(out::V, A::ExactOperator, v::V) = mul!(out, A.X, v)
RK.bound_design_product!(out::V, A::ExactOperator, v::V) = mul!(out, A.X, v)

kept_fits(k) = filter(c -> c isa Union{RK._LSStatistics,RK._LSMixedStatistics,RK._LSMixedBlockStatistics},
                      collect(Any, k.constants))
function value_and_slopes(k, live, scales...)
    copies, shadows = map(copy, live), map(zero, live)
    result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
        map(Enzyme.Duplicated, copies, shadows)..., map(Enzyme.Active, scales)...)
    result[2], shadows, result[1][length(live)+1:end]
end
@testset "kept sums of 0, and rows as written" begin
    labels = [7, 2, 11, 5]                  # neither sorted nor consecutive
    g4 = labels[mod1.(1:N, 4)]
    x5 = Float64.(mod1.(cld.(1:N, 4), 5))
    tiny = 2.0^-60 .* (x5 .== 1) .+ (x5 .== 2)
    y = tiny .+ (1 .- x5)
    o11, o1 = ones(11), ones(1)
    live, live4 = (o11, o11, -o11), [1.0, 1.0, -1.0, 0.0]
    exact(i, q = o11) = big(tiny[i]) + big(q[g4[i]]) - big(x5[i])
    grouped = (; x = x5, z = tiny, g = g4)
    X3 = [tiny ones(N) x5]
    # `loses`: the authored rows lose `tiny`, so only the kept sum is right.
    @testset "$(name)" for (name, kernel, live, data, loses) in (
            ("in brackets", exact_brackets, live, grouped, false),
            ("from the left", exact_from_left, live, grouped, true),
            ("a matrix", exact_matrix, ([1.0, 1.0, -1.0],), (; X = X3), true),
            ("a sparse matrix", exact_design, ([1.0, 1.0, -1.0],), (; X = sparse(X3)), true),
            ("a branch all rows share", exact_branch, live, grouped, false),
            ("a matrix beside the groups", exact_shared_brackets, (o1, o11, -o11),
                (; x = x5, X = reshape(tiny, :, 1), g = g4), false),
            ("an offset", exact_offset, live, (; grouped..., o = zeros(N)), true))
        bound = (; y, data...)
        f = prepare(kernel; bound)
        rows = prepare(kernel; bound, bound_statistics = false)
        @test RK._ls_proven(only(kept_fits(f)))
        for s in (0.7, 2.0^-60, 1e-30)
            @test error_of(f(live..., s), reference(exact, y, s)) <= 1e-11
            loses && s < 1e-10 && @test error_of(rows(live..., s), reference(exact, y, s)) > 1e-4
        end
        # Above the limit of the factor, and where the factor is no `Float64`.
        for s in (1e-100, 1e-160)
            @test f(live..., s) ≈ rows(live..., s) rtol = 1e-12
            loses || @test error_of(f(live..., s), reference(exact, y, s)) <= 1e-11
        end
        kernel === exact_branch && @test f(live..., -1.0) == -Inf
        # Responses rounded once, a quarter higher: `tiny + 1/4` is 1/4. What a row leaves is then
        # near the last digits of its terms, and only its exact value shows that the fit is right.
        higher(x) = [x[1], x[2] + 0.25, x[3]]
        up(x) = (x = copy(x); x[end] = nextfloat(x[end]); x)
        quarter = length(live) == 1 ? (higher(live[1]),) : (live[1], live[2] .+ 0.25, live[3])
        rounded = Float64.(big.(tiny) .+ (1.25 .- x5))
        bound = (; y = rounded, data...)
        f = prepare(kernel; bound)
        rows = prepare(kernel; bound, bound_statistics = false)
        fit = only(kept_fits(f))
        @test fit.usable && !RK._ls_proven(fit)
        beside = length(live) == 1 ? (up(quarter[1]),) : (quarter[1], quarter[2], nextfloat.(quarter[3]))
        for (at, slope) in ((quarter, -big(1)), (beside, big(nextfloat(-1.0)))), s in (0.7, 2.0^-60, 1e-30)
            right = reference(i -> big(tiny[i]) + 5//4 + slope * big(x5[i]), rounded, s)
            @test error_of(f(at..., s), right) <= 1e-11
            at === quarter && s < 1e-10 && @test error_of(rows(at..., s), right) > 1e-4
        end
    end
    # Beside the centre the squares can be too small for `Float64`: one step, signed zeros,
    # a square below the range, one in its subnormal part and one inside it.
    @testset "beside the centre" begin
        X = [X3 Float64.(g4)]
        f = prepare(exact_matrix; bound = (; y, X))
        fit = only(kept_fits(f))
        @test RK._ls_proven(fit) && fit.perm != [1 2 3 4]
        for last in (0.0, -0.0, nextfloat(0.0), -nextfloat(0.0), 1e-170, 1e-157, 1e-155, 1e-140)
            q = [1.0, 1.0, -1.0, last]
            right = reference(i -> exact(i) + big(last) * g4[i], y, 1e-30)
            value, (slopes,), (ds,) = value_and_slopes(f, (q,), 1e-30)
            @test error_of(value, right) <= 1e-11
            @test ds ≈ -N / 1e-30 rtol = 1e-11
            # One step from 0 has a single digit, and so has its product with the triangle.
            @test slopes[4] ≈ -Float64(sum(big(last) * g4[i]^2 for i in 1:N) / big(1e-30)^2) rtol =
                abs(last) < floatmin() ? 1e-2 : 1e-11
        end
    end
    @testset "two plates" begin
        bound = (; y, grouped...)
        f = prepare(exact_two; bound)
        rows = prepare(exact_two; bound, bound_statistics = false)
        for (s, u) in ((0.7, 0.7), (0.7, 1e-160), (1e-160, 0.7), (1e-160, 1e-160), (1e-30, 2.0^-60))
            right = reference(exact, y, s) + reference(exact, y, u)
            @test error_of(f(live..., s, u), right) <= 1e-11
            @test error_of(rows(live..., s, u), right) <= 1e-11
            value, slopes, (ds, du) = value_and_slopes(f, live, s, u)
            @test error_of(value, right) <= 1e-11
            @test all(iszero, Iterators.flatten(slopes))
            @test ds ≈ -N / s rtol = 1e-11
            @test du ≈ -N / u rtol = 1e-11
        end
        # A plate that runs its rows leaves the other one its sum, in either order.
        f = prepare(exact_two_orders; bound)
        rows = prepare(exact_two_orders; bound, bound_statistics = false)
        for (s, u) in ((1e-30, 1e-30), (1e-160, 1e-30))
            right = reference(exact, y, s) + reference(exact, y, u)
            @test error_of(f(live..., s, u), right) <= 1e-11
            @test error_of(rows(live..., s, u), right) > 1e-4
        end
        @test f(live..., 1e-30, 1e-160) ≈ rows(live..., 1e-30, 1e-160) rtol = 1e-12
        h = prepare_nonallocating(f, live..., 0.7, 0.7)
        @test h(live..., 1e-160, 1e-30) == f(live..., 1e-160, 1e-30)
    end
    @testset "slopes, $(name)" for (name, kernel, data) in (("in brackets", exact_brackets, (;)),
            ("from the left", exact_from_left, (;)), ("an offset", exact_offset, (; o = zeros(N))))
        f = prepare(kernel; bound = (; y, grouped..., data...))
        for s in (0.7, 2.0^-60, 1e-30), step in (0.0, eps())
            q = copy(o11); q[2] += step
            value, slopes, (ds,) = value_and_slopes(f, (o11, q, -o11), s)
            @test error_of(value, reference(i -> exact(i, q), y, s)) <= 1e-11
            setprecision(BigFloat, 1200) do
                rest = [big(y[i]) - exact(i, q) for i in 1:N]
                for (slope, column) in zip(slopes, (tiny, ones(N), x5)), j in 1:11
                    right = sum((rest[i] * column[i] for i in 1:N if g4[i] == j); init = big(0.0)) / big(s)^2
                    @test abs(slope[j] - right) <= 1e-11 * abs(right)
                end
                right = sum(abs2, rest) / big(s)^3 - N / big(s)
                @test abs(ds - right) <= 1e-11 * abs(right)
            end
        end
    end
    # A 0 without proof goes to the rows as written, also when the data change.
    @testset "not proven" begin
        # `y - o` rounds to -1, which `q = -1` meets exactly. The stored inputs leave 2^-63.
        s, far, one_, meet = 2.0^-63, fill(2.0^-63, N), ones(N), fill(0.5, N)
        cache = RK.PreparationCache()
        kept(y) = RK.prepare!(cache, exact_level_offset; bound = (; y, o = one_, g = g4))
        f, h, again = kept(meet), kept(far), kept(meet)
        @test [RK._ls_proven(only(kept_fits(k))) for k in (f, h, again)] == [true, false, true]
        @test iszero(only(kept_fits(h)).rss0)
        for (k, y, q) in ((f, meet, -0.5), (h, far, -1.0), (again, meet, -0.5), (f, meet, -0.5), (h, far, -1.0))
            @test error_of(k(fill(q, 11), s), reference(i -> big(q) + 1, y, s)) <= 1e-11
        end
        # `y - o` rounds away what the rows leave: such a fit is not measured again.
        rounded, o = Float64.(big.(tiny) .+ (1.25 .- x5)), fill(2.0^-70, N)
        f = prepare(exact_offset; bound = (; y = rounded, grouped..., o))
        rows = prepare(exact_offset; bound = (; y = rounded, grouped..., o), bound_statistics = false)
        @test !only(kept_fits(f)).usable
        # Both calls add the same 440 positive numbers, but the compiler can order the additions
        # differently. In any order each call is off by at most (N - 1) * eps() / 2, relative, to
        # first order.
        @test f(o11, 1.25 .* o11, -o11, 1e-30) ≈ rows(o11, 1.25 .* o11, -o11, 1e-30) rtol = N * eps()
        # An operator's own products can round.
        f = prepare(exact_design; bound = (; y, X = ExactOperator(X3)))
        fit = only(kept_fits(f))
        @test fit.usable && iszero(fit.rss0) && !RK._ls_proven(fit)
        rows = prepare(exact_design; bound = (; y, X = ExactOperator(X3)), bound_statistics = false)
        # Both calls add the same rows, but the compiler can order the additions differently.
        # 88 rows are about -4e23 and the other 352 about 68, so the sizes of the rows add up
        # to the size of the sum within 1.5e-21, relative. In any order of adding, each call
        # is off by at most (N - 1) * eps() / 2, relative, to first order.
        @test f([1.0, 1.0, -1.0], 1e-30) ≈ rows([1.0, 1.0, -1.0], 1e-30) rtol = N * eps()
        # A column of the matrix that is a multiple of the group's own is added to the group's
        # coefficient first. Here `2^-60 + 1 - 1` is 0 there, and the rows as written keep 2^-60.
        levels, folds = fill(2.0^-60, 11), [ones(N) fill(2.0, N) x5]
        f = prepare(exact_mixed; bound = (; y = zeros(N), X = folds, g = g4))
        fit = only(kept_fits(f))
        @test !isempty(fit.folded) && RK._ls_proven(fit)
        @test RK._ls_rss_mixed(fit, levels, ([1.0, -0.5, 0.0],)) == 0
        for s in (2.0^-60, 1e-30)
            @test error_of(f([1.0, -0.5, 0.0], levels, s), reference(i -> big(2.0^-60), zeros(N), s)) <= 1e-11
        end
        # Without a loss the 0 counts, and the rows as written lose `tiny`.
        f = prepare(exact_mixed; bound = (; y, X = X3, g = g4))
        rows = prepare(exact_mixed; bound = (; y, X = X3, g = g4), bound_statistics = false)
        @test only(kept_fits(f)).folded == [2]
        live = ([1.0, 0.75, -1.0], fill(0.25, 11))
        @test error_of(f(live..., 1e-30), reference(exact, y, 1e-30)) <= 1e-11
        @test error_of(rows(live..., 1e-30), reference(exact, y, 1e-30)) > 1e-4
        # `h / 1.25` rounds to `h`, and `h * 1.25` to `h`: no multiple of the group's own column.
        h, l = nextfloat(0.0), fill(1.25, N)
        f = prepare(exact_multiples; bound = (; y = zeros(N), X = [fill(h, N) x5], l, g = g4))
        at = ([2.0^1023, 0.0], fill(-2.0^-51, 11))
        @test error_of(f(at..., 2.0^-53), reference(i -> big(h) * big(2.0)^1023 - big(2.0^-51) * 5 // 4, zeros(N), 2.0^-53)) <= 1e-11
        # A number that is none, after finite ones of its group: no fit, and no error.
        for (what, bad) in Iterators.product((:X, :y, :l), (NaN, Inf))
            data = (; y = copy(y), X = [ones(N) x5], l = ones(N), g = g4)
            getfield(data, what)[N - 3] = bad
            f = prepare(exact_multiples; bound = data)
            @test !any(fit -> fit.usable, kept_fits(f))
            @test !isfinite(f([1.0, 2.0], o11, 1.0))
        end
        # `2^53 + 1` is no `Float64`: less a centre of `2^53` it would be 0.
        t, k = 2^53, mod1.(1:N, 2)
        y2 = Float64.(t .* (k .- 1))
        f = prepare(exact_whole; bound = (; y = y2, X = [k ones(Int, N)], o = zeros(N)))
        @test RK._ls_proven(only(kept_fits(f)))
        for (q, left) in (([t, -t], 0), ([t + 1, -t], big.(k)))
            @test error_of(f(q, 1.0), reference(i -> big(y2[i]) + (left isa Vector ? left[i] : 0), y2, 1.0)) <= 1e-11
        end
        k = mod1.(cld.(1:N, 4), 2)
        y2 = Float64.(t .* (k .- 1))
        f = prepare(exact_whole_levels; bound = (; y = y2, x = k, o = zeros(N), g = g4))
        @test RK._ls_proven(only(kept_fits(f)))
        @test error_of(f(fill(-t, 11), fill(t + 1, 11), 1.0), reference(i -> big(y2[i]) + k[i], y2, 1.0)) <= 1e-11
        # Rows that a group keeps, because its columns are not independent.
        f = prepare(exact_slopes; bound = (; y = ones(N), x = ones(N), g = g4))
        fit = only(kept_fits(f))
        @test !isempty(fit.rowgroups) && iszero(fit.rss0) && !RK._ls_proven(fit)
    end
    @testset "a residual as in threefold precision" begin
        parts = Float64[]
        for i in 1:200
            terms = [(sin(i * c), exp2(3c) * cos(i + c), eps() * sin(i - c)) for c in 1:1+i%6]
            near = Float64(sum(big(x) * (big(hi) + big(lo)) for (x, hi, lo) in terms))
            exact = setprecision(BigFloat, 2400) do
                big(near) - sum(big(x) * (big(hi) + big(lo)) for (x, hi, lo) in terms)
            end
            rest, η = RK._ls_threefold_residual!(parts, near, terms)
            @test abs(rest - exact) <= η <= 2.0^-50 * abs(rest) + 2.0^-130
        end
    end
    @testset "what counts as the stored number" begin
        exact_column(tree, data, column, X = nothing) = RK._ls_column_exact(Val(tree), data, X, column)
        a, b = [1.0, 3.0], [2.0^-60, 0.5]
        @test exact_column((:data, 1), (a,), a) && exact_column((:*, (:data, 1), -1.0), (a,), -a)
        @test exact_column((:data, 1), ([2^53 + 2, 1],), [2.0^53 + 2, 1.0])
        @test !exact_column((:data, 1), ([2^53 + 1, 1],), [2.0^53, 1.0])
        @test !exact_column((:data, 1), (big.(a) ./ 3,), a ./ 3) && exact_column((:data, 1), ([1//2, 3//4],), [0.5, 0.75])
        @test !exact_column((:+, (:data, 1), (:data, 2)), (a, b), a .+ b)
        @test exact_column((:+, (:data, 1), (:data, 2)), (a, [0.25, 0.5]), a .+ [0.25, 0.5])
        @test exact_column((:/, 1.0, (:data, 1)), (4.0,), [0.25, 0.25])
        @test !exact_column((:/, 1.0, (:data, 1)), (3.0,), [1/3, 1/3])
        @test !exact_column((:sqrt, (:data, 1)), (4.0,), [2.0, 2.0])
        @test exact_column((:data, 1), (a,), a .* [2.0 0.5; 1.0 4.0], [2.0 0.5; 1.0 4.0])
        @test !exact_column((:data, 1), (a,), a .* fill(0.1, 2, 1), fill(0.1, 2, 1))
        @test RK._ls_response_exact(Val(()), a, (), a) && !RK._ls_response_exact(Val(()), [2^53 + 1], (), [2.0^53])
        @test RK._ls_response_exact(Val(((:data, 1),)), a, ([0.5, 1.0],), a .- [0.5, 1.0])
        @test !RK._ls_response_exact(Val(((:data, 1),)), a, (b,), a .- b)
    end
end

# Not right yet. An offset inside the first bracket of the mean; the responses are the mean at whole coefficients, rounded once, and then one coefficient
# or one response is changed by one step. A call adds up the rows here, and the rows round away part of the difference that is asked for. Core 0.2.416
# used its kept fit and was nearer in these calls. Each line has the exact density, the one of 0.2.416 and today's.
# Why the kept fit is not used: nine calls have s = 1e-160, whose square is subnormal and whose inverse square overflows. In four of the other six,
# removing the offset 2^-70 rounds the response (todo `13dded0`). In the last two, removing 1/4 is exact, but the fit leaves a residual of order 1e-160,
# whose square is below the normal range that the check of the fit needs.
@kernel exact_offset_inside(t::V, q::V, r::V, s::Float64, y::V, x::V, z::V, o::V, g::Vector{Int}) = begin
    mu = (o .+ t[g] .* z) .+ (q[g] .+ r[g] .* x)
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
@testset "not right yet: as near as the rows, 0.2.416 was nearer" begin
    groups, column = mod1.(1:N, 4), Float64.(mod1.(cld.(1:N, 4), 5))
    factors = (; tiny_and_1 = 2.0^-60 .* (column .== 1) .+ (column .== 2), tiny = 2.0^-60 .* (column .== 1),
        smaller_and_1 = 1e-160 .* (column .== 1) .+ (column .== 2), plain = Float64.(mod.(3 .* cld.(1:N, 4), 17)))
    ones_, less = fill(1.0, 4), fill(-1.0, 4)
    beside = [1.0, 1.0, 1.0, nextfloat(1.0)]
    mean(t, q, r, z, o) = (o .+ t[groups] .* z) .+ (q[groups] .+ r[groups] .* column)
    @testset "$(factor), offset $(offset), $(change), s = $(s)" for (factor, offset, change, s, right, before, now) in (
        # right to 1e-11 on 0.2.416
        (:smaller_and_1, 0.25, :slope, 2.0^-60, -9894425.247387828, -9894425.247387826, -18184729.247387826),
        (:smaller_and_1, 0.25, :slope, 1e-30, -7.457200744667376e30, -7.457200744667374e30, -1.3694132276570999e31),
        # wrong on 0.2.416 too
        (:tiny_and_1, 0.0, :slope, 1e-160, -7.457200744667377e290, -1.3692046855553077e291, -1.3694132276571003e291),
        (:tiny_and_1, 2.0^-70, :slope, 1e-160, -7.457225571202772e290, -1.3692046855553077e291, -1.3694128138862452e291),
        (:tiny, 0.0, :slope, 1e-160, -7.457200744667377e290, -1.3692046855553077e291, -1.3694132276571003e291),
        (:tiny, 2.0^-70, :slope, 1e-160, -7.457229708974456e290, -1.3692046855553077e291, -1.3694132276571003e291),
        (:smaller_and_1, 2.0^-70, :response, 1e-160, -9.860723708913956e288, -9.860761315262647e288, -9.86076131841949e288),
        (:smaller_and_1, 2.0^-70, :slope, 2.0^-60, -9894458.247513713, -9894425.247387826, -18184723.747429788),
        (:smaller_and_1, 2.0^-70, :slope, 1e-30, -7.457225571202771e30, -7.457200744667374e30, -1.3694128138862452e31),
        (:smaller_and_1, 2.0^-70, :factor, 2.0^-60, -703001.2475137125, -703001.2473878275, -702995.7474297892),
        (:smaller_and_1, 2.0^-70, :factor, 1e-30, -5.423418724341509e29, -5.423418723394455e29, -5.423377346308991e29),
        (:plain, 0.0, :factor, 1e-160, -2.351052016591497e292, -2.7195979707494376e292, -2.7210770849467275e292),
        (:plain, 0.25, :factor, 1e-160, -2.351052016591497e292, -2.7195979707494376e292, -2.7210770849467275e292),
        (:plain, 2.0^-70, :response, 1e-160, -3.94429700444789e289, -3.944304526105059e289, -3.9443045261624555e289),
        (:plain, 2.0^-70, :factor, 1e-160, -2.351053639715603e292, -2.7195979707494376e292, -2.721077064258084e292),
    )
        z, o = factors[factor], fill(offset, N)
        y = setprecision(() -> Float64.(mean(big.(ones_), big.(ones_), big.(less), big.(z), big.(o))), BigFloat, 1200)
        change === :response && (y[77] = nextfloat(y[77]))
        live = (change === :factor ? beside : ones_, ones_, change === :slope ? [-1.0, -1.0, -1.0, nextfloat(-1.0)] : less)
        exact = setprecision(BigFloat, 1200) do
            left = big.(y) .- mean(map(v -> big.(v), live)..., big.(z), big.(o))
            Float64(-sum(abs2, left) / big(s)^2 / 2 - N * (log(big(s)) + log(2 * big(pi)) / 2))
        end
        @test exact ≈ right rtol = 1e-15
        bound = (; y, x = column, z, o, g = groups)
        value, rows = (prepare(exact_offset_inside; bound, bound_statistics)(live..., s) for bound_statistics in (true, false))
        @test value ≈ now rtol = 1e-12
        @test value ≈ rows rtol = 1e-12
        @test abs(before - right) < abs(now - right)      # what the landing of the first repair says about this line
    end
end

# The worst call of each kind of model and each scale among the 87 of 3,920 values that the repair makes worse (GitHub's run 52357569630, whose output
# lists all of them). The set above has those with the offset inside the first bracket. The numbers are the exact density, the one of core 0.2.418 and
# today's, which is the one of the rows as written.
const PINNED = Dict{Any,Any}()
macro pinned(name, arguments, mean)
    kernel = Symbol(:pinned_, name)
    esc(quote
        @kernel $kernel($(arguments.args...), s::Float64, y::V, x::V, z::V, X::Matrix{Float64}, o::V, g::Vector{Int}) = begin
            mu = $mean
            cells = plate(y, mu, s) do y, m, s
                normal(m, s).logpdf(y)
            end
            total::Float64 = sum(cells)
        end
        PINNED[$(QuoteNode(name))] = ($kernel, ($((a.args[1] for a in arguments.args)...), x, z, X, o, g) -> $mean)
    end)
end
@pinned lossy (t::V, q::V, r::V) q[g] .+ (r[g] .* x .+ t[g] .* z)
@pinned brackets (t::V, q::V, r::V) t[g] .* z .+ (q[g] .+ r[g] .* x)
@pinned matrix_slopes (v::V, q::V, r::V) X * v .+ q[g] .+ r[g] .* x
@pinned matrix_brackets (v::V, q::V, r::V) X * v .+ (q[g] .+ r[g] .* x)
@pinned shared_brackets (c::Float64, q::V, r::V) c .* z .+ (q[g] .+ r[g] .* x)
@pinned shared_left (c::Float64, q::V, r::V) (q[g] .+ r[g] .* x) .+ c .* z
@pinned shared_from_left (c::Float64, q::V, r::V) (c .* z .+ q[g]) .+ r[g] .* x
@pinned offset (t::V, q::V, r::V) (t[g] .* z .+ (q[g] .+ r[g] .* x)) .+ o
@pinned offset_from_left (t::V, q::V, r::V) ((t[g] .* z .+ q[g]) .+ r[g] .* x) .+ o
@pinned offset_matrix (v::V,) X * v .+ o
@kernel pinned_guarded(t::V, q::V, r::V, s::Float64, y::V, x::V, z::V, X::Matrix{Float64}, o::V, g::Vector{Int}) = begin
    mu = t[g] .* z .+ (q[g] .+ r[g] .* x)
    cells = plate(y, mu) do yi, mi
        if s > 0.0
            normal(mi, s).logpdf(yi)
        else
            -Inf
        end
    end
    total::Float64 = sum(cells)
end
PINNED[:guarded] = (pinned_guarded, PINNED[:brackets][2])
@testset "not right yet: the worst of each kind of model and scale" begin
    groups, column = mod1.(1:N, 4), Float64.(mod1.(cld.(1:N, 4), 5))
    factors = (; tiny_and_1 = 2.0^-60 .* (column .== 1) .+ (column .== 2), tiny = 2.0^-60 .* (column .== 1),
        smaller_and_1 = 1e-160 .* (column .== 1) .+ (column .== 2), plain = Float64.(mod.(3 .* cld.(1:N, 4), 17)))
    up(v::Float64) = nextfloat(v)
    up(v) = [v[1:end-1]; nextfloat(v[end])]
    @testset "$(kind), $(factor), offset $(offset), $(change), s = $(s)" for (kind, factor, offset, change, s, right, before, now) in (
        # right to 1e-11 on 0.2.418
        (:lossy, :tiny, 0.0, :none, 2.0^-60, 17894.7526121725, 17894.752612172448, 17850.7526121725),
        (:lossy, :tiny, 0.0, :none, 1e-30, 29989.79027291135, 29989.790272911236, -3.310192091915561e25),
        (:lossy, :tiny_and_1, 0.0, :none, 1e-160, 161697.65759217076, 161697.65759217084, -3.310192091915561e285),
        (:matrix_brackets, :tiny, 0.0, :last, 2.0^-60, -9894425.247387828, -9894425.24738783, -18184729.247387826),
        (:matrix_brackets, :tiny, 0.0, :last, 1e-30, -7.457200744667376e30, -7.457200744667377e30, -1.3694132276570999e31),
        (:matrix_slopes, :tiny, 0.0, :last, 2.0^-60, -9894425.247387828, -9894425.24738783, -18181957.247387826),
        (:matrix_slopes, :tiny, 0.0, :last, 1e-30, -7.457200744667376e30, -7.457200744667377e30, -1.3692046855553092e31),
        (:offset, :smaller_and_1, 0.25, :last, 2.0^-60, -9894425.247387828, -9894425.247387826, -18184729.247387826),
        (:offset, :smaller_and_1, 0.25, :last, 1e-30, -7.457200744667376e30, -7.457200744667374e30, -1.3694132276570999e31),
        (:offset_from_left, :smaller_and_1, 0.25, :first, 2.0^-60, -703001.2473878275, -703001.2473878275, 17894.752612172506),
        (:offset_from_left, :smaller_and_1, 0.25, :first, 1e-30, -5.4234187233944555e29, -5.423418723394455e29, 29989.790272911323),
        (:offset_matrix, :smaller_and_1, 0.25, :last, 2.0^-60, -39631385.24738783, -39631385.247387834, -72792601.24738783),
        (:offset_matrix, :smaller_and_1, 0.25, :last, 1e-30, -2.9828802978669504e31, -2.982880297866951e31, -5.4776529106283995e31),
        (:shared_brackets, :tiny, 0.0, :last, 2.0^-60, -9894425.247387828, -9894425.24738783, -18184729.247387826),
        (:shared_brackets, :tiny, 0.0, :last, 1e-30, -7.457200744667376e30, -7.457200744667377e30, -1.3694132276570999e31),
        (:shared_from_left, :tiny, 0.0, :last, 2.0^-60, -9894425.247387828, -9894425.24738783, -18181957.247387826),
        (:shared_from_left, :tiny, 0.0, :last, 1e-30, -7.457200744667376e30, -7.457200744667377e30, -1.3692046855553092e31),
        (:shared_left, :tiny, 0.0, :last, 2.0^-60, -9894425.247387828, -9894425.24738783, -18184729.247387826),
        (:shared_left, :tiny, 0.0, :last, 1e-30, -7.457200744667376e30, -7.457200744667377e30, -1.3694132276570999e31),
        # wrong on 0.2.418 too
        (:brackets, :plain, 0.0, :first, 1e-160, -2.351052016591497e292, -2.7195979707494376e292, -2.7210770849467275e292),
        (:guarded, :plain, 0.0, :first, 1e-160, -2.351052016591497e292, -2.7195979707494376e292, -2.7210770849467275e292),
        (:matrix_brackets, :plain, 0.0, :first, 1e-160, -9.404208066365987e292, -1.0878391882997741e293, -1.088430833978691e293),
        (:matrix_slopes, :tiny, 0.0, :first, 1e-30, 29989.790271279297, 29989.790270549838, -3.310192091915561e25),
        (:offset, :smaller_and_1, 2.0^-70, :last, 2.0^-60, -9894458.247513713, -9894425.247387826, -18184729.247387826),
        (:offset, :smaller_and_1, 2.0^-70, :last, 1e-30, -7.457225571202771e30, -7.457200744667374e30, -1.3694132276570999e31),
        (:offset, :plain, 0.0, :first, 1e-160, -2.351052016591497e292, -2.7195979707494376e292, -2.7210770849467275e292),
        (:offset_from_left, :smaller_and_1, 2.0^-70, :first, 2.0^-60, -703001.2475137125, -703001.2473878275, 17894.752612172506),
        (:offset_from_left, :tiny_and_1, 2.0^-70, :none, 1e-30, -9.47053554129284e19, 29989.79027291135, -3.310192091915561e25),
        (:offset_matrix, :smaller_and_1, 2.0^-70, :last, 2.0^-60, -39631517.24751371, -39631385.247387834, -72792601.24738783),
        (:offset_matrix, :tiny_and_1, 2.0^-70, :none, 1e-30, -9.47053554129284e19, 29989.79027291135, -3.310192091915561e25),
        (:shared_brackets, :plain, 0.0, :first, 1e-160, -9.404208066365987e292, -1.0878391882997741e293, -1.088430833978691e293),
        (:shared_from_left, :tiny, 0.0, :first, 1e-30, 29989.790271279297, 29989.790270549838, -3.310192091915561e25),
    )
        z, o = factors[factor], fill(offset, N)
        kernel, mean = PINNED[kind]
        one_matrix = kind === :offset_matrix
        X = one_matrix ? [z ones(N) column] : reshape(z, :, 1)
        first_one = startswith(string(kind), "shared") ? 1.0 : startswith(string(kind), "matrix") ? [1.0] : fill(1.0, 4)
        centre = one_matrix ? ([1.0, 1.0, -1.0],) : (first_one, fill(1.0, 4), fill(-1.0, 4))
        in_big(live) = mean(map(v -> big.(v), live)..., big.(column), big.(z), big.(X), big.(o), groups)
        y = setprecision(() -> Float64.(in_big(centre)), BigFloat, 1200)
        change === :response && (y[77] = nextfloat(y[77]))
        live = change === :last ? (centre[1:end-1]..., up(centre[end])) : change === :first ? (up(centre[1]), centre[2:end]...) : centre
        exact = setprecision(BigFloat, 1200) do
            Float64(-sum(abs2, big.(y) .- in_big(live)) / big(s)^2 / 2 - N * (log(big(s)) + log(2 * big(pi)) / 2))
        end
        @test exact ≈ right rtol = 1e-15
        bound = (; y, x = column, z, X, o, g = groups)
        value, rows = (prepare(kernel; bound, bound_statistics)(live..., s) for bound_statistics in (true, false))
        @test value ≈ now rtol = 1e-12
        @test value ≈ rows rtol = 1e-12
        @test abs(before - right) < abs(now - right)
    end
end
end
