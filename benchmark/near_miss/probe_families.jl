# Near-miss families. Each family holds one benchmark-shaped base model and
# sibling spellings / sibling laws on the same data. A cliff between siblings
# whose mathematics has the same cost structure marks an overspecific fast path.
include(joinpath(@__DIR__, "harness.jl"))
import LogExpFunctions
include(joinpath(@__DIR__, "factor_variants.jl"))

# usage: julia probe_families.jl [families] [rows] [variant regex] [matrix columns]
const N = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 2000
const K = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 5
rng = MersenneTwister(42)
x = randn(rng, N)
w = 0.5 .+ rand(rng, N)
z = randn(rng, N)
X = randn(rng, N, K)
xd = Float64.(rand(rng, 1:5, N))             # discrete covariate, 5 values
g_sorted = repeat(1:50; inner = N ÷ 50)       # 50 groups, contiguous runs
g_shuf = g_sorted[randperm(rng, N)]           # same groups, no runs
h_cross = rand(rng, 1:20, N)                  # a second, crossed grouping
y = 0.3 .+ 0.7 .* x .+ 0.5 .* randn(rng, N)
ypos = exp.(y)
ybin = Int.(rand(rng, N) .< 1 ./ (1 .+ exp.(-(0.2 .+ 0.5 .* xd))))
ybinc = Int.(rand(rng, N) .< 1 ./ (1 .+ exp.(-(0.2 .+ 0.5 .* x))))
ycnt = [rand(rng, 0:6) for _ in 1:N]
ntr = fill(8, N)

fam = isempty(ARGS) ? "ABCDFGRS" : ARGS[1]
if occursin('H', fam)
    include(joinpath(@__DIR__, "structured_cholesky.jl"))
    probe_structured_cholesky(PROBE_FILTER)
end
report_header()
record(r) = report(r, N)
if occursin('F', fam)
    include(joinpath(@__DIR__, "plate_folds.jl"))
    probe_folds(xd, w)
    probe_model_folds(x, y, w)
end

# ---------------------------------------------------------------- A: Gaussian
if occursin('A', fam)
    A0 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x, sigma)
    end
    record(probe("A-gauss", "A0 Normal.(a+b*x, sigma)", A0, (; x), (; y)))
    A1 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        mu = a .+ b .* x
        y .~ Normal.(mu, sigma)
    end
    record(probe("A-gauss", "A1 mu on its own line", A1, (; x), (; y)))
    A2 = @rkppl begin
        a ~ Normal(0, 5); beta[axes(X, 2)] .~ Normal.(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ X * beta, sigma)
    end
    record(probe("A-gauss", "A2 a + X*beta (K=$K)", A2, (; X), (; y)))
    A2x = @rkppl begin
        beta[axes(X, 2)] .~ Normal.(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(X * beta, sigma)
    end
    record(probe("A-gauss", "A2x X*beta", A2x, (; X), (; y)))
    if K > 0
        X_intercept = copy(X)
        X_intercept[:, 1] .= 1.0
        record(probe("A-gauss", "A2c intercept column in X", A2x, (; X = X_intercept), (; y)))
    end
    A2n = @rkppl begin
        beta[axes(X, 2)] .~ Normal.(0, 2); sigma ~ Exponential(1.0)
        mu = X * beta
        y .~ Normal.(mu, sigma)
    end
    record(probe("A-gauss", "A2n named X*beta", A2n, (; X), (; y)))
    A2w = @rkppl begin
        a ~ Normal(0, 5); beta[axes(X, 2)] .~ Normal.(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ X * beta, sigma .* w)
    end
    record(probe("A-gauss", "A2w a + X*beta, row scales", A2w, (; X, w), (; y)))
    A3 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x, sigma .* w)
    end
    record(probe("A-gauss", "A3 scale sigma .* w (w data)", A3, (; x, w), (; y)))
    A3p = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x, sigma ./ sqrt.(precision))
    end
    record(probe("A-gauss", "A3p scale sigma ./ sqrt.(precision)", A3p,
                 (; x, precision = inv.(w .^ 2)), (; y)))
    A3m = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        mu = muladd.(b, x, a)
        y .~ Normal.(mu, sigma .* w)
    end
    record(probe("A-gauss", "A3m muladd location, weighted scale", A3m,
                 (; x, w), (; y)))
    A3t = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x .* z, sigma .* w)
    end
    record(probe("A-gauss", "A3t product location, weighted scale", A3t,
                 (; x, z, w), (; y)))
    A4 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y .~ LogNormal.(a .+ b .* x, sigma)
    end
    record(probe("A-gauss", "A4 LogNormal sibling", A4, (; x), (; y = ypos)))
    A5 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        @plate for i in eachindex(y)
            y[i] ~ Normal(a + b * x[i], sigma)
        end
    end
    record(probe("A-gauss", "A5 @plate loop spelling", A5, (; x), (; y)))
    A6 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); c ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x .+ c .* x .^ 2, sigma)
    end
    record(probe("A-gauss", "A6 + c .* x.^2 (linear in theta)", A6, (; x), (; y)))
    A7 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(exp.(a .+ b .* x), sigma)
    end
    record(probe("A-gauss", "A7 exp link (control: per-row)", A7, (; x), (; y)))
    A8 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0); nu ~ Gamma(2, 0.1)
        y .~ StudentT.(nu, a .+ b .* x, sigma)
    end
    record(probe("A-gauss", "A8 StudentT (control: per-row)", A8, (; x), (; y)))
    A9 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); c ~ Normal(0, 1); d ~ Normal(0, 1)
        y .~ Normal.(a .+ b .* x, exp.(c .+ d .* z))
    end
    record(probe("A-gauss", "A9 modeled scale exp(c+d*z)", A9, (; x, z), (; y)))
    A10 = @rkppl begin
        m ~ Normal(0, 5); sigma ~ Exponential(1.0)
        y .~ Normal.(m, sigma)
    end
    record(probe("A-gauss", "A10 iid Normal.(m, sigma) scalar m", A10, (;), (; y)))
    A11 = @rkppl begin
        b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        alpha[levels(g)] .~ Normal.(0, 2); gamma[levels(h)] .~ Normal.(0, 2)
        y .~ Normal.(alpha[g] .+ gamma[h] .+ b .* x, sigma)
    end
    record(probe("A-gauss", "A11 crossed alpha[g] + gamma[h]", A11, (; x, g = g_sorted, h = h_cross), (; y)))
    A12 = @rkppl begin
        sigma ~ Exponential(1.0)
        alpha[levels(g)] .~ Normal.(0, 2); beta[axes(X, 2)] .~ Normal.(0, 2)
        y .~ Normal.(alpha[g] .+ X * beta, sigma)
    end
    record(probe("A-gauss", "A12 alpha[g] + X*beta", A12, (; X, g = g_sorted), (; y)))
    A13 = @rkppl begin
        b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        alpha[levels(g)] .~ Normal.(0, 2)
        y .~ Normal.(alpha[g] .+ b .* x, sigma)
    end
    record(probe("A-gauss", "A13 alpha[g] + b*x sorted g", A13, (; x, g = g_sorted), (; y)))
    record(probe("A-gauss", "A13s alpha[g] + b*x shuffled g", A13, (; x, g = g_shuf), (; y)))
    A14 = @rkppl begin
        b ~ Normal(0, 2); sigma ~ Exponential(1.0); nu ~ Gamma(2, 0.1)
        alpha[levels(g)] .~ Normal.(0, 2)
        y .~ StudentT.(nu, alpha[g] .+ b .* x, sigma)
    end
    record(probe("A-gauss", "A14 StudentT alpha[g] sorted", A14, (; x, g = g_sorted), (; y)))
    record(probe("A-gauss", "A14s StudentT alpha[g] shuffled", A14, (; x, g = g_shuf), (; y)))
    A15 = @rkppl begin
        sigma ~ Exponential(1.0)
        X = hcat(x, z)
        alpha[levels(g)] .~ Normal.(0, 2); beta[axes(X, 2)] .~ Normal.(0, 2)
        y .~ Normal.(alpha[g] .+ X * beta, sigma)
    end
    record(probe("A-gauss", "A15 alpha[g] + hcat(x,z)*beta", A15, (; x, z, g = g_sorted), (; y)))
    A16 = @rkppl begin
        b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        alpha[levels(g)] .~ Normal.(0, 2)
        @scan begin
            s[1] ~ Normal(0, 1)
            for t in 2:T
                s[t] ~ Normal(s[t - 1], 1)
            end
        end
        y .~ Normal.(alpha[g] .+ b .* x, sigma)
    end
    record(probe("A-gauss", "A16 alpha[g] beside three-step scan", A16,
        (; x, g = g_sorted, T = 3), (; y, s = [0.5, -0.25, 0.1])))
    A17 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y[:] .~ Normal.(a .+ b .* x, sigma)
    end
    record(probe("A-gauss", "A17 whole-column colon", A17, (; x), (; y)))
end

# ------------------------------------------------- B: discrete-covariate GLMs
if occursin('B', fam)
    B0 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ BernoulliLogit.(a .+ b .* x)
    end
    record(probe("B-glm", "B0 BernoulliLogit, x discrete", B0, (; x = xd), (; y = ybin)))
    record(probe("B-glm", "B0c BernoulliLogit, x continuous", B0, (; x), (; y = ybinc)))
    B1 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ Bernoulli.(logistic.(a .+ b .* x))
    end
    record(probe("B-glm", "B1 Bernoulli(logistic), discrete", B1, (; x = xd), (; y = ybin)))
    record(probe("B-glm", "B1c Bernoulli(logistic), contin.", B1, (; x), (; y = ybinc)))
    B2 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ Poisson.(exp.(a .+ b .* x))
    end
    record(probe("B-glm", "B2 Poisson(exp), discrete", B2, (; x = xd), (; y = ycnt)))
    record(probe("B-glm", "B2c Poisson(exp), continuous", B2, (; x), (; y = ycnt)))
    # Two copies of every row: the fewest at which a cell is multiplied by its
    # row count, so the weighted plate has the least to gain over the
    # unweighted one. The discrete rows above repeat each row hundreds of times.
    doubled(values) = repeat(values[1:N ÷ 2]; inner = 2)
    record(probe("B-glm", "B0d BernoulliLogit, two copies per row", B0,
        (; x = doubled(x)), (; y = doubled(ybinc))))
    record(probe("B-glm", "B2d Poisson(exp), two copies per row", B2,
        (; x = doubled(x)), (; y = doubled(ycnt))))
    # A yes/no response on two small integer covariates, as trial-by-trial
    # learning data have them: counts of earlier outcomes over 25 trials, so
    # most rows occur a few times and some once. `B0ts` multiplies the
    # covariates by 400: at the points the probes are timed at nearly every
    # logit is then beyond 37, where a scalar softplus returns early and vector
    # code cannot. Their own generator leaves the data of later families as it was.
    B0t = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2); c ~ Normal(0, 2)
        y .~ BernoulliLogit.(a .+ b .* hits .+ c .* misses)
    end
    trials = MersenneTwister(4242)
    trial = [(i - 1) % 25 for i in 1:N]
    hits = [rand(trials, 0:t) for t in trial]
    misses = trial .- hits
    yhit = Int.(rand(trials, N) .< 1 ./ (1 .+ exp.(-(1.0 .- 0.2 .* hits .+ 0.1 .* misses))))
    record(probe("B-glm", "B0t BernoulliLogit, two integer covariates", B0t,
        (; hits, misses), (; y = yhit)))
    record(probe("B-glm", "B0ts BernoulliLogit, integer covariates, saturated", B0t,
        (; hits = 400 .* hits, misses = 400 .* misses), (; y = yhit)))
    B3 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ Binomial.(n, logistic.(a .+ b .* x))
    end
    record(probe("B-glm", "B3 Binomial(n, logistic), discr.", B3, (; x = xd, n = ntr), (; y = ycnt)))
    record(probe("B-glm", "B3c Binomial(n, logistic), cont.", B3, (; x, n = ntr), (; y = ycnt)))
    # A one-entry trials vector broadcasts the same count over the observations
    # and selects the count plate through the ordinary model binding.
    record(probe("B-glm", "B3v Binomial-logit plate, discrete", B3, (; x = xd, n = [8]), (; y = ycnt)))
    record(probe("B-glm", "B3vc Binomial-logit plate, continuous", B3, (; x, n = [8]), (; y = ycnt)))
    B1p = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ Bernoulli.(normcdf.(a .+ b .* x))
    end
    B1h = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ Bernoulli.(cexpexp.(a .+ b .* x))
    end
    B3p = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ Binomial.(n, normcdf.(a .+ b .* x))
    end
    B3h = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ Binomial.(n, cexpexp.(a .+ b .* x))
    end
    record(probe("B-glm", "B1p Bernoulli, probit link", B1p, (; x), (; y = ybinc)))
    record(probe("B-glm", "B1h Bernoulli, cloglog link", B1h, (; x), (; y = ybinc)))
    record(probe("B-glm", "B3p Binomial, probit link", B3p, (; x, n = ntr), (; y = ycnt)))
    record(probe("B-glm", "B3h Binomial, cloglog link", B3h, (; x, n = ntr), (; y = ycnt)))
    B4 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2); phi ~ Exponential(1.0)
        y .~ NegativeBinomial2.(exp.(a .+ b .* x), phi)
    end
    record(probe("B-glm", "B4 NegBinomial2, discrete", B4, (; x = xd), (; y = ycnt)))
    record(probe("B-glm", "B4c NegBinomial2, continuous", B4, (; x), (; y = ycnt)))
    for (name, prior, response, trials) in (
            ("NB1", :(p ~ Beta(2, 2)), :(NegativeBinomial.(exp.(eta), p)), false),
            ("ZIP", :(p ~ Beta(2, 2)), :(ZeroInflatedPoisson.(exp.(eta), p)), false),
            ("hurdle", :(p ~ Beta(2, 2)), :(HurdlePoisson.(exp.(eta), p)), false),
            ("ZIB", :(p ~ Beta(2, 2)), :(ZeroInflatedBinomial.(n, logistic.(eta), p)), true),
            ("beta-binomial", :(phi ~ Exponential(1.0)), :(BetaBinomial2.(n, logistic.(eta), phi)), true),
            ("binomial probit", nothing, :(Binomial.(n, normcdf.(eta))), true),
            ("binomial cloglog", nothing, :(Binomial.(n, cexpexp.(eta))), true))
        body = Expr(:block, :(a ~ Normal(0, 1)), :(b ~ Normal(0, 2)))
        prior === nothing || push!(body.args, prior)
        push!(body.args, :(eta = a .+ b .* x), :(y .~ $response))
        model = ReactiveKernelsPPL.RKPPLModel(body, @__MODULE__)
        for (layout, covariate) in (("discrete", xd), ("continuous", x))
            inputs = trials ? (; x = covariate, n = ntr) : (; x = covariate)
            record(probe("B-glm", "B4 $name, $layout", model, inputs, (; y = ycnt)))
        end
    end
    B4r = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ NegativeBinomial.(exp.(a .+ b .* x), p)
    end
    record(probe("B-glm", "B4r NegBinomial shape, discrete", B4r, (; x = xd, p = 0.35), (; y = ycnt)))
    record(probe("B-glm", "B4rc NegBinomial shape, continuous", B4r, (; x, p = 0.35), (; y = ycnt)))
    record(probe("B-glm", "B4rt NegBinomial shape, larger counts", B4r, (; x, p = 0.35), (; y = 70 .+ ycnt)))
    # Capture histories: one array per individual, scored by a function of
    # this module. Equal histories in separate arrays are one row.
    history_score(history, p) = sum(h ? log(p) : log1p(-p) for h in history; init = 0.0)
    B11 = @rkppl begin
        p ~ Beta(2, 2)
        @plate for i in eachindex(histories)
            histories[i] ~ LogDensity(history_score, p)
        end
    end
    record(probe("B-glm", "B11 capture histories, 32 distinct", B11, (;),
        (; histories = [Bool[isodd(i >> j) for j in 0:4] for i in 1:N])))
    record(probe("B-glm", "B11c capture histories, all distinct", B11, (;),
        (; histories = [Bool[isodd((i * 2654435761) >> j) for j in 0:19] for i in 1:N])))
    B5 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        @plate for i in eachindex(y)
            y[i] ~ Bernoulli(logistic(a + b * x[i]))
        end
    end
    record(probe("B-glm", "B5 @plate Bernoulli, discrete", B5, (; x = xd), (; y = ybin)))
    record(probe("B-glm", "B5c @plate Bernoulli, continuous", B5, (; x), (; y = ybinc)))
    B6 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        p = logistic.(a .+ b .* x)
        y .~ Bernoulli.(p)
    end
    B7 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ Bernoulli.(LogExpFunctions.logistic.(a .+ b .* x))
    end
    for (label, model) in (("B6 named link", B6), ("B7 qualified link", B7))
        record(probe("B-glm", "$label, discrete", model, (; x = xd), (; y = ybin)))
        record(probe("B-glm", "$label, continuous", model, (; x), (; y = ybinc)))
    end
    B8 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y[axes(y, 1)] .~ BernoulliLogit.(a .+ b .* x)
    end
    record(probe("B-glm", "B8 whole-column axes, discrete", B8, (; x = xd), (; y = ybin)))
    record(probe("B-glm", "B8c whole-column axes, continuous", B8, (; x), (; y = ybinc)))
    B9 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ Poisson.(exp.(a .+ b .* x) .* exposure)
    end
    B9log = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y .~ PoissonLog.(a .+ b .* x .+ log_exposure)
    end
    record(probe("B-glm", "B9 rate times exposure", B9, (; x, exposure = w), (; y = ycnt)))
    record(probe("B-glm", "B9log positive exposure offset", B9log, (; x, log_exposure = log.(w)), (; y = ycnt)))
    B10 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 2)
        y[:] .~ Binomial.(n, logistic.(a .+ b .* x))
    end
    record(probe("B-glm", "B10 whole-column binomial", B10, (; x, n = ntr), (; y = ycnt)))
end

# ---------------------------------------------------- C: grouped intercepts
if occursin('C', fam)
    C0 = @rkppl begin
        m ~ Normal(0, 5); t ~ Exponential(1.0); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        alpha[levels(g)] .~ Normal.(m, t)
        y .~ Normal.(alpha[g] .+ b .* x, sigma)
    end
    record(probe("C-group", "C0 Normal, alpha[g] sorted g", C0, (; x, g = g_sorted), (; y)))
    record(probe("C-group", "C0s Normal, alpha[g] shuffled g", C0, (; x, g = g_shuf), (; y)))
    C1 = @rkppl begin
        m ~ Normal(0, 5); t ~ Exponential(1.0); b ~ Normal(0, 2)
        alpha[levels(g)] .~ Normal.(m, t)
        y .~ BernoulliLogit.(alpha[g] .+ b .* x)
    end
    record(probe("C-group", "C1 BernoulliLogit, sorted g", C1, (; x, g = g_sorted), (; y = ybinc)))
    record(probe("C-group", "C1s BernoulliLogit, shuffled g", C1, (; x, g = g_shuf), (; y = ybinc)))
    C2 = @rkppl begin
        m ~ Normal(0, 5); t ~ Exponential(1.0); b ~ Normal(0, 2)
        alpha[levels(g)] .~ Normal.(m, t)
        y .~ Poisson.(exp.(alpha[g] .+ b .* x))
    end
    record(probe("C-group", "C2 Poisson, sorted g", C2, (; x, g = g_sorted), (; y = ycnt)))
    record(probe("C-group", "C2s Poisson, shuffled g", C2, (; x, g = g_shuf), (; y = ycnt)))
    C3 = @rkppl begin
        m ~ Normal(0, 5); t ~ Exponential(1.0); b ~ Normal(0, 2); sigma ~ Exponential(1.0); nu ~ Gamma(2, 0.1)
        alpha[levels(g)] .~ Normal.(m, t)
        y .~ StudentT.(nu, alpha[g] .+ b .* x, sigma)
    end
    record(probe("C-group", "C3 StudentT, sorted g", C3, (; x, g = g_sorted), (; y)))
    record(probe("C-group", "C3s StudentT, shuffled g", C3, (; x, g = g_shuf), (; y)))
    C4 = @rkppl begin
        m ~ Normal(0, 5); t ~ Exponential(1.0); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        alpha[levels(g)[2:end]] .~ Normal.(m, t)
        y .~ Normal.(alpha[g] .+ b .* x, sigma)
    end
    record(probe("C-group", "C4 Normal, reference level", C4, (; x, g = g_sorted), (; y)))
    g_missing = replace(g_sorted, 1 => missing)
    record(probe("C-group", "C5 Normal, missing group", C0, (; x, g = g_missing), (; y)))
    for (law, base, obs) in ((:bernoulli, "C1", ybinc), (:poisson, "C2", ycnt))
        for (suffix, form) in (("r", :reference), ("m", :missing), ("x", :bound_matrix),
                ("h", :hcat), ("t", :scan))
            model, inputs, observed = factor_case(law, form, x, z, g_sorted, obs)
            record(probe("C-group", "$base$suffix $law, $form", model, inputs, observed))
        end
    end
end

# ------------------------------------------- D: shared-parameter normalizers
# Every law below has per-row work plus terms that read only shared values.
# The per-row minimum is one transcendental (or none) per row.
if occursin('D', fam)
    D0 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); sigma ~ Exponential(1.0)
        y .~ Normal.(exp.(a .+ b .* x), sigma)
    end
    record(probe("D-shared", "D0 Normal, shared sigma", D0, (; x), (; y)))
    D1 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); sigma ~ Exponential(1.0); nu ~ Gamma(2, 0.1)
        y .~ StudentT.(nu, exp.(a .+ b .* x), sigma)
    end
    record(probe("D-shared", "D1 StudentT, shared nu sigma", D1, (; x), (; y)))
    D2 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); sigma ~ Exponential(1.0)
        y .~ LogNormal.(exp.(a .+ b .* x), sigma)
    end
    record(probe("D-shared", "D2 LogNormal, shared sigma", D2, (; x), (; y = ypos)))
    D3 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); alpha ~ Exponential(1.0)
        y .~ Gamma.(alpha, exp.(a .+ b .* x) ./ alpha)
    end
    record(probe("D-shared", "D3 Gamma, shared shape", D3, (; x), (; y = ypos)))
    D3s = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); alpha ~ Exponential(1.0)
        y .~ Gamma.(alpha, exp.(a .+ b .* x))
    end
    record(probe("D-shared", "D3s Gamma, shared shape and log scale", D3s, (; x), (; y = ypos)))
    D4 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); k ~ LogNormal(0.0, 0.3)
        y .~ Weibull.(k, exp.(a .+ b .* x))
    end
    record(probe("D-shared", "D4 Weibull, shared shape", D4, (; x), (; y = ypos)))
    D5 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); sigma ~ Exponential(1.0)
        y .~ Cauchy.(exp.(a .+ b .* x), sigma)
    end
    record(probe("D-shared", "D5 Cauchy, shared sigma", D5, (; x), (; y)))
    D6 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); sigma ~ Exponential(1.0)
        y .~ Laplace.(exp.(a .+ b .* x), sigma)
    end
    record(probe("D-shared", "D6 Laplace, shared sigma", D6, (; x), (; y)))
    D7 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); sigma ~ Exponential(1.0)
        y .~ Logistic.(exp.(a .+ b .* x), sigma)
    end
    record(probe("D-shared", "D7 Logistic, shared sigma", D7, (; x), (; y)))
    D8 = @rkppl begin
        nu ~ Gamma(2, 0.1)
        y .~ TDist.(nu)
    end
    record(probe("D-shared", "D8 TDist, shared nu", D8, (;), (; y)))
    D8s = @rkppl begin
        nu ~ Gamma(2, 0.1)
        y .~ StudentT.(nu, 0, 1)
    end
    record(probe("D-shared", "D8s StudentT, unit scale", D8s, (;), (; y)))
    D8e = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        y .~ Exponential.(exp.(a .+ b .* x))
    end
    record(probe("D-shared", "D8e Exponential, log scale", D8e, (; x), (; y = ypos)))
    D9 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); lambda ~ Exponential(1.0)
        y .~ InverseGaussian.(exp.(a .+ b .* x), lambda)
    end
    record(probe("D-shared", "D9 InverseGaussian, shared shape", D9, (; x), (; y = ypos)))
    D10 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        y .~ NegativeBinomial.(exp.(a .+ b .* x), 0.4)
    end
    record(probe("D-shared", "D10 NegativeBinomial, log shape", D10, (; x), (; y = ycnt)))
    D11 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); kappa ~ Exponential(1.0)
        y .~ BetaLogit.(a .+ b .* x, kappa)
    end
    record(probe("D-shared", "D11 Beta, shared precision", D11, (; x), (; y = 1 ./ (1 .+ ypos))))
    D12 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); phi ~ Exponential(1.0)
        y .~ BetaBinomial2.(n, logistic.(a .+ b .* x), phi)
    end
    record(probe("D-shared", "D12 Beta-binomial, shared precision", D12, (; x, n = ntr), (; y = ycnt)))
    D13 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); theta ~ Exponential(1.0)
        y .~ Weibull.(exp.(a .+ b .* x), theta)
    end
    record(probe("D-shared", "D13 Weibull, log shape and shared scale", D13, (; x), (; y = ypos)))
    D13n = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); theta ~ Exponential(1.0)
        eta = a .+ b .* x
        k = exp.(eta)
        y .~ Weibull.(k, theta)
    end
    record(probe("D-shared", "D13n Weibull, named log shape and shared scale", D13n, (; x), (; y = ypos)))
    D14 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        y .~ Laplace.(0, exp.(a .+ b .* x))
    end
    record(probe("D-shared", "D14 Laplace, inline log scale", D14, (; x), (; y)))
    D14n = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        eta_s = a .+ b .* x
        s = exp.(eta_s)
        y .~ Laplace.(0, s)
    end
    record(probe("D-shared", "D14n Laplace, named log scale", D14n, (; x), (; y)))
    D15 = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        y .~ Logistic.(0, exp.(a .+ b .* x))
    end
    record(probe("D-shared", "D15 Logistic, inline log scale", D15, (; x), (; y)))
    D15n = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        eta_s = a .+ b .* x
        s = exp.(eta_s)
        y .~ Logistic.(0, s)
    end
    record(probe("D-shared", "D15n Logistic, named log scale", D15n, (; x), (; y)))
end


# ------------------------------------------- G: count regressions, small and wide
# The shapes of the small count regressions in the benchmark suites (a cubic
# trend over 40 rows, with and without one effect per row) and their wide
# siblings over a design matrix.
if occursin('G', fam)
    yr = collect(range(-1.0, 1.0; length = 40)); yr2 = yr .^ 2; yr3 = yr .^ 3
    cnt40 = [rand(rng, 0:30) for _ in 1:40]; trials40 = fill(40, 40)
    G0 = @rkppl begin
        alpha ~ Normal(0, 10); b1 ~ Normal(0, 10); b2 ~ Normal(0, 10); b3 ~ Normal(0, 10)
        counts .~ Poisson.(exp.(alpha .+ b1 .* yr .+ b2 .* yr2 .+ b3 .* yr3))
    end
    record(probe("G-count", "G0 Poisson cubic, 40 rows", G0, (; yr, yr2, yr3), (; counts = cnt40)))
    G1 = @rkppl begin
        alpha ~ Normal(0, 10); b1 ~ Normal(0, 10); b2 ~ Normal(0, 10)
        counts .~ Binomial.(trials, logistic.(alpha .+ b1 .* yr .+ b2 .* yr2))
    end
    record(probe("G-count", "G1 Binomial quadratic, 40 rows", G1, (; yr, yr2, trials = trials40), (; counts = cnt40)))
    G2 = @rkppl begin
        alpha ~ Normal(0, 10); b1 ~ Normal(0, 10); b2 ~ Normal(0, 10); b3 ~ Normal(0, 10)
        s ~ Exponential(1.0)
        eps[axes(counts, 1)] .~ Normal.(0, s)
        counts .~ Poisson.(exp.(alpha .+ b1 .* yr .+ b2 .* yr2 .+ b3 .* yr3 .+ eps))
    end
    record(probe("G-count", "G2 Poisson cubic + row effects", G2, (; yr, yr2, yr3), (; counts = cnt40)))
    G3 = @rkppl begin
        a ~ Normal(0, 1); beta[axes(X, 2)] .~ Normal.(0, 1)
        y .~ Poisson.(exp.(a .+ X * beta))
    end
    record(probe("G-count", "G3 Poisson a + X*beta (K=$K)", G3, (; X), (; y = ycnt)))
    G4 = @rkppl begin
        a ~ Normal(0, 1); beta[axes(X, 2)] .~ Normal.(0, 1)
        y .~ Binomial.(n, logistic.(a .+ X * beta))
    end
    record(probe("G-count", "G4 Binomial a + X*beta (K=$K)", G4, (; X, n = ntr), (; y = ycnt)))
    G5 = @rkppl begin
        a ~ Normal(0, 1); beta[axes(X, 2)] .~ Normal.(0, 1)
        y .~ BernoulliLogit.(a .+ X * beta)
    end
    record(probe("G-count", "G5 BernoulliLogit a + X*beta", G5, (; X), (; y = ybinc)))
end

# ------------------------------------- S: one scale for every row, through a link
# The scale of every row is one value. S0 samples it; the others compute it from
# an unconstrained value with `exp`, by name, inline, or from a difference. Each
# has one exponential to evaluate per call, so no sibling should cost more per
# row than S0's law does. S5 is the control whose scale differs by row.
if occursin('S', fam)
    S0 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x, sigma)
    end
    record(probe("S-links", "S0 Normal, sampled sigma", S0, (; x), (; y)))
    S1 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); ls ~ Normal(0, 1)
        s = exp(ls)
        y .~ Normal.(a .+ b .* x, s)
    end
    record(probe("S-links", "S1 Normal, named s = exp(ls)", S1, (; x), (; y)))
    S2 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); ls ~ Normal(0, 1)
        y .~ Normal.(a .+ b .* x, exp(ls))
    end
    record(probe("S-links", "S2 Normal, inline exp(ls)", S2, (; x), (; y)))
    S3 = @rkppl begin
        a ~ Normal(0, 1); k ~ Ordered(Normal(0, 2), 3)
        s = exp(k[3] - k[1])
        mu = a .+ k[2] .* x
        y .~ Normal.(mu, s)
    end
    record(probe("S-links", "S3 Normal, s = exp(k[3] - k[1])", S3, (; x), (; y)))
    S4 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); ls ~ Normal(0, 1)
        s = exp(ls)
        y .~ StudentT.(4.0, a .+ b .* x, s)
    end
    record(probe("S-links", "S4 StudentT(4), s = exp(ls)", S4, (; x), (; y)))
    S4c = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
        y .~ StudentT.(4.0, a .+ b .* x, sigma)
    end
    record(probe("S-links", "S4c StudentT(4), sampled sigma", S4c, (; x), (; y)))
    S5 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); c ~ Normal(0, 1); d ~ Normal(0, 1)
        y .~ Normal.(a .+ b .* x, exp.(c .+ d .* z))
    end
    record(probe("S-links", "S5 Normal, row scale exp.(c+d*z)", S5, (; x, z), (; y)))
    # The same scale under a name: a definition only the law reads.
    S5n = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); c ~ Normal(0, 1); d ~ Normal(0, 1)
        sd = exp.(c .+ d .* z)
        y .~ Normal.(a .+ b .* x, sd)
    end
    record(probe("S-links", "S5n Normal, named row scale", S5n, (; x, z), (; y)))
    S6 = @rkppl begin
        a ~ Normal(0, 5); b ~ Normal(0, 2); ltau ~ Normal(0, 1)
        y .~ Normal.(a .+ b .* x, exp(-0.5 * ltau))
    end
    record(probe("S-links", "S6 Normal, exp(-0.5 * ltau)", S6, (; x), (; y)))
    for (label, law) in (("Laplace", :Laplace), ("Cauchy", :Cauchy), ("Logistic", :Logistic),
                         ("LogNormal", :LogNormal))
        response = law === :LogNormal ? ypos : y
        linked = ReactiveKernelsPPL.RKPPLModel(quote
            a ~ Normal(0, 5); b ~ Normal(0, 2); ls ~ Normal(0, 1)
            s = exp(ls)
            y .~ $law.(a .+ b .* x, s)
        end, @__MODULE__)
        record(probe("S-links", "S7 $label, s = exp(ls)", linked, (; x), (; y = response)))
        sampled = ReactiveKernelsPPL.RKPPLModel(quote
            a ~ Normal(0, 5); b ~ Normal(0, 2); sigma ~ Exponential(1.0)
            y .~ $law.(a .+ b .* x, sigma)
        end, @__MODULE__)
        record(probe("S-links", "S7c $label, sampled sigma", sampled, (; x), (; y = response)))
    end
    # Other laws with one linked parameter for every row, beside the same law
    # with that parameter sampled on its own scale.
    for (label, linked_rhs, sampled_rhs, prior, response) in (
            ("Exponential scale", :(Exponential.(exp(t))), :(Exponential.(theta)), :(Exponential(1.0)), ypos),
            ("Gamma scale", :(Gamma.(2.0, exp(t))), :(Gamma.(2.0, theta)), :(Exponential(1.0)), ypos),
            ("Weibull scale", :(Weibull.(1.5, exp(t))), :(Weibull.(1.5, theta)), :(Exponential(1.0)), ypos),
            ("InverseGaussian mean", :(InverseGaussian.(exp(t), 2.0)), :(InverseGaussian.(theta, 2.0)),
                :(Exponential(1.0)), ypos),
            ("Poisson rate", :(Poisson.(exp(t))), :(Poisson.(theta)), :(Exponential(1.0)), ycnt),
            ("NegativeBinomial2 mean", :(NegativeBinomial2.(exp(t), 3.0)), :(NegativeBinomial2.(theta, 3.0)),
                :(Exponential(1.0)), ycnt))
        linked = ReactiveKernelsPPL.RKPPLModel(quote
            t ~ Normal(0, 1)
            y .~ $linked_rhs
        end, @__MODULE__)
        record(probe("S-links", "S8 $label, exp(t)", linked, (;), (; y = response)))
        sampled = ReactiveKernelsPPL.RKPPLModel(quote
            theta ~ $prior
            y .~ $sampled_rhs
        end, @__MODULE__)
        record(probe("S-links", "S8c $label, sampled", sampled, (;), (; y = response)))
    end
    # What "one value for every row" covers. S9a: an intercept-only predictor
    # written as a named definition. S9b: a row vector whose entries
    # are equal, which is not one value by its type and stays per row.
    S9a = @rkppl begin
        t ~ Normal(0, 1)
        eta = t
        y .~ Gamma.(2.0, exp.(eta))
    end
    record(probe("S-links", "S9a Gamma scale, exp.(eta), eta = t", S9a, (;), (; y = ypos)))
    S9b = @rkppl begin
        t ~ Normal(0, 1)
        y .~ Gamma.(2.0, exp.(t .+ zrow))
    end
    record(probe("S-links", "S9b Gamma scale, exp.(t .+ zeros)", S9b, (; zrow = zeros(N)), (; y = ypos)))
    # A linked parameter beside the primary one, one value for every row, and
    # the same parameter sampled on its own scale.
    for (label, linked_rhs, sampled_rhs, response) in (
            ("Gamma shape", :(Gamma.(exp(t), 1.5)), :(Gamma.(theta, 1.5)), ypos),
            ("Weibull shape", :(Weibull.(exp(t), 1.5)), :(Weibull.(theta, 1.5)), ypos),
            ("NegativeBinomial2 phi", :(NegativeBinomial2.(2.0, exp(t))), :(NegativeBinomial2.(2.0, theta)), ycnt),
            ("StudentT nu", :(StudentT.(exp(t), 0.3, 1.2)), :(StudentT.(theta, 0.3, 1.2)), y))
        linked = ReactiveKernelsPPL.RKPPLModel(quote
            t ~ Normal(0, 1)
            y .~ $linked_rhs
        end, @__MODULE__)
        record(probe("S-links", "S10 $label, exp(t)", linked, (;), (; y = response)))
        sampled = ReactiveKernelsPPL.RKPPLModel(quote
            theta ~ Exponential(1.0)
            y .~ $sampled_rhs
        end, @__MODULE__)
        record(probe("S-links", "S10c $label, sampled", sampled, (;), (; y = response)))
    end
    # The count laws had a link-space route before any other law did.
    S11 = @rkppl begin
        t ~ Normal(0, 1)
        y .~ Bernoulli.(logistic(t))
    end
    record(probe("S-links", "S11 Bernoulli, logistic(t)", S11, (;), (; y = ybinc)))
    S11c = @rkppl begin
        p ~ Beta(1.0, 1.0)
        y .~ Bernoulli.(p)
    end
    record(probe("S-links", "S11c Bernoulli, sampled p", S11c, (;), (; y = ybinc)))
    # A parameter of the unit interval, one value for every row. Its converted
    # value has lost the complement, which the law's density reads beside it.
    yunit = 1 ./ (1 .+ exp.(-y))
    S12a = @rkppl begin
        t ~ Normal(0, 1)
        y .~ BetaLogit.(t, 3.0)
    end
    record(probe("S-links", "S12 Beta mean, logit t", S12a, (;), (; y = yunit)))
    S12b = @rkppl begin
        t ~ Normal(0, 1)
        y .~ BetaBinomial2.(ntr, logistic(t), 3.0)
    end
    record(probe("S-links", "S12 BetaBinomial2 mean, logistic(t)", S12b, (; ntr), (; y = ycnt)))
    S12c = @rkppl begin
        t ~ Normal(0, 1)
        y .~ NegativeBinomial.(2.5, logistic(t))
    end
    record(probe("S-links", "S12 NegativeBinomial p, logistic(t)", S12c, (;), (; y = ycnt)))
    S12d = @rkppl begin
        t ~ Normal(0, 1)
        y .~ BetaLogit.(0.3, exp(t))
    end
    record(probe("S-links", "S12 Beta precision, exp(t)", S12d, (;), (; y = yunit)))
    # A shared mean beside a precision per row: what the logit alone decides
    # is converted once and each row derives its shapes. And the reverse, a
    # mean per row beside a shared precision, which stays in link space.
    S12e = @rkppl begin
        t ~ Normal(0, 1)
        c ~ Normal(0, 1)
        y .~ BetaLogit.(t, exp.(c .+ 0.1 .* z))
    end
    record(probe("S-links", "S12 Beta mean, precision per row", S12e, (; z), (; y = yunit)))
    S12f = @rkppl begin
        t ~ Normal(0, 1)
        c ~ Normal(0, 1)
        y .~ BetaLogit.(t .+ c .* z, 3.0)
    end
    record(probe("S-links", "S12 Beta mean per row", S12f, (; z), (; y = yunit)))
end

# ------------------------------------------------------ R: hand-written loops
if occursin('R', fam)
    include(joinpath(@__DIR__, "reference.jl"))
    import ReactiveKernelsPPL.SpecialFunctions: loggamma
    refs = Any[]
    u3 = 0.1 .* randn(MersenneTwister(1), 3); u4 = 0.1 .* randn(MersenneTwister(1), 4)
    u2 = 0.1 .* randn(MersenneTwister(1), 2); u54 = 0.1 .* randn(MersenneTwister(1), 54)
    push!(refs, time_ref("R normal a+b*x (row loop)", ref_normal, u3, x, y))
    push!(refs, time_ref("R normal exp link", ref_normal_exp, u3, x, y))
    push!(refs, time_ref("R studentt exp link", ref_student_exp, u4, x, y, loggamma))
    push!(refs, time_ref("R gamma log mean", ref_gamma_exp, u3, x, ypos, log.(ypos), loggamma))
    push!(refs, time_ref("R weibull log scale", ref_weibull_exp, u3, x, log.(ypos)))
    push!(refs, time_ref("R cauchy exp link", ref_cauchy_exp, u3, x, y))
    push!(refs, time_ref("R laplace exp link", ref_laplace_exp, u3, x, y))
    push!(refs, time_ref("R logistic exp link", ref_logistic_exp, u3, x, y))
    push!(refs, time_ref("R bernoulli-logit continuous", ref_bernoulli_logit, u2, x, ybinc))
    push!(refs, time_ref("R poisson continuous", ref_poisson, u2, x, ycnt, Float64(sum(ycnt)),
        sum(x .* ycnt), sum(loggamma.(ycnt .+ 1.0))))
    push!(refs, time_ref("R normal alpha[g] shuffled", ref_normal_group, u54, x, y, g_shuf, 50))
    push!(refs, time_ref("R normal alpha[g] sorted", ref_normal_group, u54, x, y, g_sorted, 50))
    @printf("\n%-34s %14s %12s %12s %8s %8s %6s\n", "hand reference", "value", "dens ns", "grad ns",
        "d ns/row", "g ns/row", "allocs")
    for r in refs
        @printf("%-34s %14.6f %12.0f %12.0f %8.2f %8.2f %6d\n", r.name, r.value, r.t_density,
            r.t_gradient, r.t_density / N, r.t_gradient / N, r.allocs)
    end
end
