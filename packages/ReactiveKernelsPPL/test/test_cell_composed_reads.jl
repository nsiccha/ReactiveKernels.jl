# A `@plate` cell reads a model vector at a position it computes from
# per-index values, as the Julia loop does: `haz[win[c][j - 1]]` in a `@scan`
# step, with data `win[c]` one index vector per cell, reads entry `j - 1` of
# `win[c]` and then that entry of `haz`; `haz[win[c][2]]` and `haz[c + 1]` in
# an ordinary cell statement likewise. The cell binds the per-index part once
# (`w = win[c]`, `k = c + 1`) and the position reads it there, the spelling
# cells lowered before. Before, the cell refused such a read: "cell reads index
# the loop variable (`v[i]`) or gather through an index column (`v[g[i]]`) …
# (cross-index reads need `@scan`)", inside a `@scan` too (snag
# `rkppl-determinis-09ba7a5f`, from BRM's cohort-by-lag model).
module CellComposedReadsTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions
import DifferentiationInterface as DI
import Enzyme

_logistic(x) = inv(1 + exp(-x))

# Cohorts `c` start on day `c`; cohort `c` meets day `win[c][j]` at lag `j`
# (the last day repeats past the end), also as the matrix row `winm[c, :]`.
# `take[t]` lists the entries of the cohorts' profiles, laid end to end, that
# fall on day `t`.
function cohort_data(n, L)
    win = [[min(c + j - 1, n) for j in 1:(L - 1)] for c in 1:n]
    take = [[(t - l - 1) * L + l + 1 for l in 0:(L - 1) if t - l >= 1] for t in 1:n]
    return Dict{Symbol,Any}(:adm => collect(range(1.0, 6.0; length = n)),
        :hx => collect(range(-1.0, 1.0; length = n)), :stay => fill(1 / L, L),
        :win => win, :winm => permutedims(reduce(hcat, win)), :start => collect(1:n),
        :take => take, :y => [mod(7t, 13) for t in 1:n])
end

# One cohort's profile through its scan, `pre` before the scan; `read(c, j)`
# is the hazard the cohort meets at step `j`.
function cohort_program(read, L; pre = ())
    quote
        kappa ~ Beta(2, 20)
        b ~ Normal(0, 1)
        haz = logistic.(b .* hx .- 2)
        @plate for c in eachindex(adm)
            $(pre...)
            @scan begin
                V[1] = 1.0
                S[1] = 1.0
                for j in 2:$L
                    V[j] = V[j - 1] * (1 - $(read(:c, :j)))
                    S[j] = S[j - 1] * (1 - kappa * V[j - 1] * (1 - $(read(:c, :j))))
                end
            end
            sched[c] = adm[c] .* S .* stay
        end
        flat = reduce(vcat, sched)
        @plate for t in eachindex(y)
            y[t] ~ Poisson(sum(flat[take[t]]) + 0.1)
        end
    end
end

function build(program, data)
    plan = lower_rkppl(program, Tuple(keys(data)); mod = @__MODULE__, conditioned = (:y,))
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    sampler = prepare_sampler(built, bound, zeros(built.layout.total);
        backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
    return (; built, sampler, names = coordinate_names(built.layout))
end

value_gradient(f, u) = sampler_value_and_gradient!(f.sampler, similar(u), u)

# Value against `oracle(u)`, gradient against its central finite differences.
function check(f, oracle, points)
    for u in points
        value, gradient = value_gradient(f, u)
        @test value ≈ oracle(u) rtol = 1e-12
        h = cbrt(eps(Float64))
        fd = map(eachindex(u)) do i
            up, dn = copy(u), copy(u)
            up[i] += h
            dn[i] -= h
            (oracle(up) - oracle(dn)) / (2h)
        end
        @test gradient ≈ fd rtol = 1e-6 atol = 1e-8
    end
end

# The cohort model's density by loops, at unconstrained `kappa` (logit), `b`.
function cohort_oracle(d, L, u)
    kappa, b = _logistic(u[1]), u[2]
    haz = _logistic.(b .* d[:hx] .- 2)
    lp = logpdf(Beta(2, 20), kappa) + log(kappa) + log1p(-kappa) + logpdf(Normal(0, 1), b)
    flat = Float64[]
    for c in eachindex(d[:adm])
        V, S = ones(L), ones(L)
        for j in 2:L
            h = haz[d[:win][c][j - 1]]
            V[j] = V[j - 1] * (1 - h)
            S[j] = S[j - 1] * (1 - kappa * V[j - 1] * (1 - h))
        end
        append!(flat, d[:adm][c] .* S .* d[:stay])
    end
    for t in eachindex(d[:y])
        lp += logpdf(Poisson(sum(flat[d[:take][t]]) + 0.1), d[:y][t])
    end
    return lp
end

const POINTS = ([-2.5, 0.2], [-1.0, -0.4], [0.3, 0.9])

@testset "a cell scan reads a model vector at a position computed per index" begin
    n, L = 40, 9
    d = cohort_data(n, L)
    saved = deepcopy(d)
    composed = build(cohort_program((c, j) -> :(haz[win[$c][$j - 1]]), L), d)
    @test composed.names == [:kappa, :b]
    check(composed, u -> cohort_oracle(d, L, u), POINTS)
    # The spelling that lowered before, and other positions naming the same
    # entries: a per-index number, the loop variable itself, a matrix row.
    hoisted = build(cohort_program((c, j) -> :(hz[$j - 1]), L; pre = (:(hz = haz[win[c]]),)), d)
    others = [build(cohort_program(read, L), d) for read in (
        (c, j) -> :(haz[min(start[$c] + $j - 2, $n)]),
        (c, j) -> :(haz[min($c + $j - 2, $n)]),
        (c, j) -> :(haz[winm[$c, $j - 1]]))]
    for u in POINTS
        value, gradient = value_gradient(composed, u)
        for f in (hoisted, others...)
            v, g = value_gradient(f, u)
            @test v ≈ value rtol = 1e-14
            @test g ≈ gradient rtol = 1e-13
        end
    end
    @test isequal(d, saved)
end

@testset "a stochastic cell scan reads a model vector at a composed position" begin
    n, L = 6, 4
    d = cohort_data(n, L)
    d[:y] = [0.5 + 0.1c for c in 1:n]
    program(read; pre = ()) = quote
        b ~ Normal(0, 1)
        s ~ Exponential(1)
        haz = logistic.(b .* hx .- 2)
        @plate for c in eachindex(adm)
            $(pre...)
            @scan begin
                h[1] ~ Normal(0, 1)
                for t in 2:$L
                    h[t] ~ Normal($read * h[t - 1], s)
                end
            end
            loc[c] = h[$L]
            y[c] ~ Normal(loc[c], 1)
        end
    end
    composed = build(program(:(haz[win[c][t - 1]])), d)
    local_ = build(program(:(haz[w[t - 1]]); pre = (:(w = win[c]),)), d)
    @test composed.names == local_.names
    for k in 1:3
        u = [0.2 * sin(k + i) for i in eachindex(composed.names)]
        v1, g1 = value_gradient(composed, u)
        v2, g2 = value_gradient(local_, u)
        @test v1 ≈ v2 rtol = 1e-14
        @test g1 ≈ g2 rtol = 1e-13
    end
end

@testset "a cell statement reads a model vector at a composed position" begin
    n = 6
    d = cohort_data(n, 4)
    d[:y] = [0.5 + 0.1c for c in 1:n]
    oracle(u) = let b = u[1], haz = _logistic.(u[1] .* d[:hx] .- 2)
        logpdf(Normal(0, 1), b) +
            sum(logpdf(Normal(haz[d[:win][c][2]], 1), d[:y][c]) for c in 1:n)
    end
    for read in (:(haz[win[c][2]]), :(haz[min(c + 1, $n)]), :(haz[min(start[c] + 1, $n)]))
        # Whole-column evaluation (the response observed after the plate)
        # and the retained plate cell (the response observed in it).
        for program in (quote
                    b ~ Normal(0, 1)
                    haz = logistic.(b .* hx .- 2)
                    @plate for c in eachindex(adm)
                        loc[c] = $read
                    end
                    y .~ Normal.(loc, 1)
                end, quote
                    b ~ Normal(0, 1)
                    haz = logistic.(b .* hx .- 2)
                    @plate for c in eachindex(adm)
                        loc[c] = $read
                        y[c] ~ Normal(loc[c], 1)
                    end
                end)
            check(build(program, d), oracle, ([0.1], [-0.7], [1.3]))
        end
    end
end
end
