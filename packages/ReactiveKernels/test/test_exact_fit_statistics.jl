# Bound least-squares statistics of data that the model meets exactly or almost
# exactly, at scales down to exp(-300). A call divides the kept sum of squares
# by the square of the scale, so an error of the kept centre that no ordinary
# scale shows is a wrong density at a small one (todo `0xr7nr0`). The reference
# is the density of the stored inputs in 1200 bits, not the authored rows:
# beside an exact fit the rows' own rounding can be the larger error.
module ExactFitStatisticsTests
using ReactiveKernels, LinearAlgebra, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme
using ReactiveKernels: prepare, prepare_ad, ad_value_and_gradient!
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

# Data met exactly give a kept sum of exactly 0, which a call does not use: it can also be a
# sum below the range of a square. Such a call adds up the rows as the kernel writes them. In
# `t * z + (q + r * x)` the brackets carry the value: `(2^-60 + 1) - 1` is 0. Before, the call
# added up rows formed from the fit's terms, in their order.
@kernel exact_brackets(t::V, q::V, r::V, s::Float64, y::V, x::V, z::V, g::Vector{Int}) = begin
    mu = t[g] .* z .+ (q[g] .+ r[g] .* x)
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    total::Float64 = sum(cells)
end
# Both means in front of both plates: one region, whose second plate must not run after the
# first one is refused.
@kernel exact_two(t::V, q::V, r::V, s::Float64, y::V, x::V, z::V, g::Vector{Int}) = begin
    mu = t[g] .* z .+ (q[g] .+ r[g] .* x)
    nu = q[g] .+ r[g] .* x
    cells = plate(y, mu, s) do y, m, s
        normal(m, s).logpdf(y)
    end
    others = plate(x, nu, s) do y, m, s
        normal(m, 1.0 + s).logpdf(y)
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
collapsed(k) = occursin("_ls_rss", string(code_expr(k)))
@testset "a kept sum of 0 gives the call to the rows as written" begin
    g4 = mod1.(1:N, 4)
    x5 = Float64.(mod1.(cld.(1:N, 4), 5))
    tiny = 2.0^-60 .* (x5 .== 1) .+ (x5 .== 2)
    y = tiny .+ (1 .- x5)
    ones4, one1 = ones(4), ones(1)
    exact(i, t = one1[1], q = ones4, r = -ones4) =
        big(t) * tiny[i] + big(q[g4[i]]) + big(r[g4[i]]) * x5[i]
    fit = RK._ls_statistics_grouped(g4, (tiny, ones(N), x5), y)
    @test fit.usable && fit.blocks == 4 && isempty(fit.rowgroups)
    @test RK._ls_rss_grouped(fit, (ones4, ones4, -ones4)) == 0
    scales = (0.7, 2.0^-60, 1e-30, 1e-160)
    @testset "$(name)" for (name, kernel, t, data, other) in (
            ("one plate", exact_brackets, ones4, (; z = tiny), false),
            ("two plates", exact_two, ones4, (; z = tiny), true),
            ("a branch all rows share", exact_branch, ones4, (; z = tiny), false),
            ("a matrix beside the groups", exact_shared_brackets, one1, (; X = reshape(tiny, :, 1)), false))
        bound = (; y, x = x5, data..., g = g4)
        f = prepare(kernel; bound)
        rows = prepare(kernel; bound, bound_statistics = false)
        @test collapsed(f)
        for s in scales
            right = reference(exact, y, s) + (other ? reference(i -> 1 - big(x5[i]), x5, 1.0 + s) : 0.0)
            value = f(t, ones4, -ones4, s)
            @test error_of(value, right) <= 1e-11
            @test value ≈ rows(t, ones4, -ones4, s) rtol = 1e-12
        end
        kernel === exact_branch && @test f(t, ones4, -ones4, -1.0) == -Inf
    end
    @testset "slopes, $(name)" for (name, kernel) in (("one plate", exact_brackets), ("a branch", exact_branch))
        f = prepare(kernel; bound = (; y, x = x5, z = tiny, g = g4))
        for s in (0.7, 2.0^-60, 1e-30), step in (0.0, eps())
            q = [1.0, 1.0 + step, 1.0, 1.0]
            live = (copy(ones4), q, -ones4)
            shadows = map(zero, live)
            result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(f), Enzyme.Active,
                map(Enzyme.Duplicated, live, shadows)..., Enzyme.Active(s))
            @test error_of(result[2], reference(i -> exact(i, 1.0, q), y, s)) <= 1e-11
            setprecision(BigFloat, 1200) do
                rest = [big(y[i]) - exact(i, 1.0, q) for i in 1:N]
                for (slopes, column) in zip(shadows, (tiny, ones(N), x5)), j in 1:4
                    right = sum(rest[i] * column[i] for i in 1:N if g4[i] == j) / big(s)^2
                    @test abs(slopes[j] - right) <= 1e-11 * abs(right)
                end
                right = sum(abs2, rest) / big(s)^3 - N / big(s)
                @test abs(result[1][4] - right) <= 1e-11 * abs(right)
            end
        end
    end
end
end
