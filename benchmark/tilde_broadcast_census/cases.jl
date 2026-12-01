# Shared case list of the `@rkppl` sampling-statement census (todo 09chm7e of
# ReactiveKernels:wren:tilde-broadcast, 2026-11-30). Included by `probes.jl`
# (lowers each program with ReactiveKernelsPPL) and by `julia_reference.jl`
# (evaluates the same statements literally in Julia with Distributions.jl).
# Pure Julia: no package but LinearAlgebra.
#
#   case(id, expected_in_julia, body; inputs, obs, refs, same)
# `expected_in_julia` is my reading before any run; `julia_reference.jl` is what
# decides. `refs` are hand-written densities naming each candidate meaning.
using LinearAlgebra

# ---- hand-written reference densities (Distributions.jl parametrizations) ----
ref_normal(x, m, s) = -0.5 * ((x - m) / s)^2 - log(s) - 0.5 * log(2pi)
function simpson(f, a, b, n = 4000)
    h = (b - a) / n
    acc = f(a) + f(b)
    for i in 1:n-1
        acc += (isodd(i) ? 4 : 2) * f(a + i * h)
    end
    return acc * h / 3
end
Phi(z) = 0.5 + simpson(t -> exp(-t^2 / 2) / sqrt(2pi), 0.0, z)
ref_truncnormal(x, m, s, lo, hi) = ref_normal(x, m, s) -
    log((hi == Inf ? 1.0 : Phi((hi - m) / s)) - (lo == -Inf ? 0.0 : Phi((lo - m) / s)))
ref_expo(x, theta) = -x / theta - log(theta)
ref_cauchy(x, m, s) = -log(pi * s * (1 + ((x - m) / s)^2))
ref_poisson(k, lam) = k * log(lam) - lam - log(factorial(k))
ref_bern(b, p) = b == 1 ? log(p) : log1p(-p)
ref_logistic(x) = 1 / (1 + exp(-x))
function ref_mvn(x, mu, S)
    L = cholesky(Symmetric(Matrix(S))).L
    z = L \ (collect(x) .- collect(mu))
    return -0.5 * dot(z, z) - sum(log, diag(L)) - length(z) / 2 * log(2pi)
end

# ---- fixed inputs ----
const Y3 = [0.5, 0.1, -0.4]
const MVEC = [1.0, -2.0, 3.0]
const SVEC = [0.5, 1.5, 2.5]
const M = 0.7
const S = 2.0
const MM = [1.0 -2.0 3.0; 0.5 0.0 -1.0]
const V1 = [0.7]
const V2 = [1.0, -2.0]
const V6 = [1.0, -2.0, 3.0, 0.5, 0.0, -1.0]
const R3 = [1.0 -2.0 3.0]
const MU3 = [0.2, -0.3, 0.5]
const S3 = [1.0 0.3 0.1; 0.3 2.0 0.2; 0.1 0.2 1.5]
const Y23 = [0.5 0.1 -0.4; 1.2 -0.7 0.3]
const K3 = [0, 2, 5]
const B3 = [1, 0, 1]
const C3 = [1, 3, 2]
const YY = [[0.5, 0.1], [-0.4]]
const MU2 = [1.0, -2.0]
const MMR = [[1.0, -2.0], [3.0]]

# Caller-owned laws (rkppl-use §2, "Caller-owned sampling RHS definitions").
normal_lpdf(y, mu) = -log(2pi) / 2 - (y - mu)^2 / 2
struct MyNormal{A,B}
    mu::A
    sigma::B
end

const CASES = Any[]
case(args...; kw...) = push!(CASES, (args, kw))

# =============================================================================
# A. Declared array (a parameter), top level
# =============================================================================
sh(v) = sum(ref_normal.(v.x, M, S))
pe(v) = sum(ref_normal.(v.x, MVEC, S))
ps(v) = sum(ref_normal.(v.x, M, SVEC))
case("A01", "valid: one Normal, shared", :(begin x[1:3] .~ Normal.(m, s) end);
    inputs = (; m = M, s = S), refs = ("shared" => sh,))
case("A02", "valid: one Normal, shared", :(begin x[1:3] .~ Normal(m, s) end);
    inputs = (; m = M, s = S), refs = ("shared" => sh,), same = "A01")
case("A03", "valid: one Normal per element", :(begin x[1:3] .~ Normal.(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element mean" => pe,))
case("A04", "MethodError: Normal(::Vector, ::Float64)", :(begin x[1:3] .~ Normal(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element mean" => pe,))
case("A05", "MethodError: Normal(::Float64, ::Vector)", :(begin x[1:3] .~ Normal(m, svec) end);
    inputs = (; m = M, svec = SVEC), refs = ("per-element scale" => ps,))
case("A05b", "valid: one Normal per element", :(begin x[1:3] .~ Normal.(m, svec) end);
    inputs = (; m = M, svec = SVEC), refs = ("per-element scale" => ps,))
case("A06", "MethodError: Normal(::Vector, ::Float64)", :(begin x[1:3] .~ Normal([1.0, -2.0, 3.0], s) end);
    inputs = (; s = S), refs = ("per-element mean" => pe,))
case("A06b", "valid: one Normal per element", :(begin x[1:3] .~ Normal.([1.0, -2.0, 3.0], s) end);
    inputs = (; s = S), refs = ("per-element mean" => pe,))
pmu(v) = sum(ref_normal.(v.mu, 0, 1)) + sum(ref_normal.(v.x, v.mu, S))
case("A07", "MethodError: Normal(::Vector, ::Float64)", :(begin
        mu[1:3] .~ Normal.(0, 1)
        x[1:3] .~ Normal(mu, s)
    end); inputs = (; s = S), refs = ("per-element mean mu" => pmu,))
case("A07b", "valid: one Normal per element", :(begin
        mu[1:3] .~ Normal.(0, 1)
        x[1:3] .~ Normal.(mu, s)
    end); inputs = (; s = S), refs = ("per-element mean mu" => pmu,))
pd(v) = sum(ref_normal.(v.x, 2 .* MVEC, S))
case("A08", "MethodError: Normal(::Vector, ::Float64)", :(begin
        d = mvec .* 2
        x[1:3] .~ Normal(d, s)
    end); inputs = (; mvec = MVEC, s = S), refs = ("per-element mean 2mvec" => pd,))
case("A08b", "valid: one Normal per element", :(begin
        d = mvec .* 2
        x[1:3] .~ Normal.(d, s)
    end); inputs = (; mvec = MVEC, s = S), refs = ("per-element mean 2mvec" => pd,))
case("A08c", "MethodError: Normal(::Vector, ::Float64)", :(begin x[1:3] .~ Normal(mvec .* 2, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element mean 2mvec" => pd,))
case("A08d", "valid: one Normal per element", :(begin x[1:3] .~ Normal.(mvec .* 2, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element mean 2mvec" => pd,))
case("A09", "invalid: a 3-vector is not one draw of a univariate Normal",
    :(begin x[1:3] ~ Normal(m, s) end); inputs = (; m = M, s = S), refs = ("shared" => sh,))
case("A10", "MethodError: Normal(::Vector, ::Float64)", :(begin x[1:3] ~ Normal(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element mean" => pe,))
case("A11", "invalid: the right-hand side is a Vector{Normal}, not a distribution",
    :(begin x[1:3] ~ Normal.(mvec, s) end); inputs = (; mvec = MVEC, s = S),
    refs = ("per-element mean" => pe,))
case("A12", "invalid: a 3-vector is not one draw of a univariate Normal",
    :(begin x[1:3] ~ Normal.(m, s) end); inputs = (; m = M, s = S), refs = ("shared" => sh,))
case("A13", "MethodError: Normal(::Vector, ::Int)", :(begin z ~ Normal(zeros(3), 1) end);
    refs = ("3 elements, mean 0" => v -> sum(ref_normal.(v.z, 0, 1)),))
case("A14", "MethodError: Normal(::Vector, ::Float64)", :(begin z ~ Normal(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element mean" => v -> sum(ref_normal.(v.z, MVEC, S)),))
case("A15", "valid if z is a 3-array: one Normal per element", :(begin z .~ Normal.(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element mean" => v -> sum(ref_normal.(v.z, MVEC, S)),))
case("A15b", "MethodError: Normal(::Vector, ::Float64)", :(begin z .~ Normal(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element mean" => v -> sum(ref_normal.(v.z, MVEC, S)),))
case("A15c", "valid with supplied z: one Normal per element", :(begin z .~ Normal.(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), obs = (; z = Y3))
hn(v) = sum(ref_truncnormal.(v.x, 0.0, S, 0.0, Inf))
case("A16", "valid: shared", :(begin x[1:3] .~ truncated.(Normal.(0, s), 0, Inf) end);
    inputs = (; s = S), refs = ("shared half-normal" => hn,))
case("A17", "valid: shared", :(begin x[1:3] .~ truncated(Normal(0, s), 0, Inf) end);
    inputs = (; s = S), refs = ("shared half-normal" => hn,), same = "A16")
case("A18", "valid: shared (a Normal object broadcasts as a scalar)",
    :(begin x[1:3] .~ truncated.(Normal(0, s), 0, Inf) end);
    inputs = (; s = S), refs = ("shared half-normal" => hn,), same = "A16")
case("A19", "valid: shared (Normal.(0, s) over numbers is one Normal)",
    :(begin x[1:3] .~ truncated(Normal.(0, s), 0, Inf) end);
    inputs = (; s = S), refs = ("shared half-normal" => hn,), same = "A16")
tpe(v) = sum(ref_truncnormal.(v.x, MVEC, S, 0.0, Inf))
case("A20", "valid: one truncated Normal per element",
    :(begin x[1:3] .~ truncated.(Normal.(mvec, s), 0, Inf) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element truncated" => tpe,))
case("A21", "MethodError: Normal(::Vector, ::Float64)",
    :(begin x[1:3] .~ truncated(Normal(mvec, s), 0, Inf) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element truncated" => tpe,))
case("A22", "MethodError: Normal(::Vector, ::Float64)",
    :(begin x[1:3] .~ truncated.(Normal(mvec, s), 0, Inf) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element truncated" => tpe,))
case("A23", "MethodError: truncated(::Vector{Normal}, …)",
    :(begin x[1:3] .~ truncated(Normal.(mvec, s), 0, Inf) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element truncated" => tpe,))
ex(v) = sum(ref_expo.(v.x, SVEC))
exs(v) = sum(ref_expo.(v.x, S))
case("A24", "valid: one Exponential per element", :(begin x[1:3] .~ Exponential.(svec) end);
    inputs = (; svec = SVEC), refs = ("per-element scale" => ex,))
case("A24b", "MethodError: Exponential(::Vector)", :(begin x[1:3] .~ Exponential(svec) end);
    inputs = (; svec = SVEC), refs = ("per-element scale" => ex,))
case("A24c", "valid: shared", :(begin x[1:3] .~ Exponential(s) end);
    inputs = (; s = S), refs = ("shared" => exs,))
case("A24d", "valid: shared", :(begin x[1:3] .~ Exponential.(s) end);
    inputs = (; s = S), refs = ("shared" => exs,), same = "A24c")
cpe(v) = sum(ref_cauchy.(v.x, MVEC, S))
case("A25", "valid: one Cauchy per element", :(begin x[1:3] .~ Cauchy.(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element location" => cpe,))
case("A25b", "MethodError: Cauchy(::Vector, ::Float64)", :(begin x[1:3] .~ Cauchy(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element location" => cpe,))
bpe(v) = sum(ref_normal.(v.B, MM, S))
case("A26", "valid: one Normal per entry", :(begin B[1:2, 1:3] .~ Normal.(MM, s) end);
    inputs = (; MM, s = S), refs = ("per-entry mean" => bpe,))
case("A26b", "MethodError: Normal(::Matrix, ::Float64)", :(begin B[1:2, 1:3] .~ Normal(MM, s) end);
    inputs = (; MM, s = S), refs = ("per-entry mean" => bpe,))
case("A26c", "valid: shared", :(begin B[1:2, 1:3] .~ Normal(m, s) end);
    inputs = (; m = M, s = S), refs = ("shared" => v -> sum(ref_normal.(v.B, M, S)),))
case("A27", "valid: a 2-vector broadcasts along rows (entry (i,j) takes v2[i])",
    :(begin B[1:2, 1:3] .~ Normal.(v2, s) end); inputs = (; v2 = V2, s = S),
    refs = ("per-row mean (Julia)" => v -> sum(ref_normal.(v.B, V2, S)),))
case("A27b", "DimensionMismatch: a 2×3 array against a 3-vector",
    :(begin B[1:2, 1:3] .~ Normal.(mvec, s) end); inputs = (; mvec = MVEC, s = S),
    refs = ("per-column mean" => v -> sum(ref_normal.(v.B, MVEC', S)),))
case("A27c", "DimensionMismatch: a 2×3 array against a 6-vector",
    :(begin B[1:2, 1:3] .~ Normal.(v6, s) end); inputs = (; v6 = V6, s = S),
    refs = ("column-major per-entry mean" => v -> sum(ref_normal.(vec(v.B), V6, S)),))
case("A27d", "valid: a 1×3 row broadcasts along columns",
    :(begin B[1:2, 1:3] .~ Normal.(r3, s) end); inputs = (; r3 = R3, s = S),
    refs = ("per-column mean (Julia)" => v -> sum(ref_normal.(v.B, R3, S)),))
case("A28", "DimensionMismatch: 3 against 2", :(begin x[1:3] .~ Normal.(v2, s) end);
    inputs = (; v2 = V2, s = S))
case("A28b", "valid: a length-1 vector extends, shared", :(begin x[1:3] .~ Normal.(v1, s) end);
    inputs = (; v1 = V1, s = S), refs = ("shared" => sh,))
case("A28c", "DimensionMismatch: 3 against 6", :(begin x[1:3] .~ Normal.(v6, s) end);
    inputs = (; v6 = V6, s = S))
case("A29", "valid: shared (Ref marks a shared argument)", :(begin x[1:3] .~ Normal.(mvec, Ref(s)) end);
    inputs = (; mvec = MVEC, s = S), refs = ("per-element mean" => pe,))
case("A30", "valid: one Categorical, shared", :(begin
        w ~ Dirichlet([1.0, 1.0, 1.0])
        k[1:3] .~ Categorical(w)
    end); discrete = (; k = C3))
case("A30b", "MethodError: Categorical(::Float64)", :(begin
        w ~ Dirichlet([1.0, 1.0, 1.0])
        k[1:3] .~ Categorical.(w)
    end); discrete = (; k = C3))

# =============================================================================
# B. Observed array (data), top level
# =============================================================================
osh(v) = ref_normal(v.t, 0, 1) + sum(ref_normal.(Y3, M + v.t, S))
ope(v) = ref_normal(v.t, 0, 1) + sum(ref_normal.(Y3, MVEC .+ v.t, S))
case("B01", "valid: one Normal, shared", :(begin
        t ~ Normal(0, 1)
        y .~ Normal.(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared" => osh,))
case("B02", "valid: one Normal, shared", :(begin
        t ~ Normal(0, 1)
        y .~ Normal(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared" => osh,), same = "B01")
case("B03", "valid: one Normal per element", :(begin
        t ~ Normal(0, 1)
        y .~ Normal.(mvec .+ t, s)
    end); inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-element mean" => ope,))
case("B04", "MethodError: Normal(::Vector, ::Float64)", :(begin
        t ~ Normal(0, 1)
        y .~ Normal(mvec .+ t, s)
    end); inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-element mean" => ope,))
case("B05", "invalid: a 3-vector is not one draw of a univariate Normal", :(begin
        t ~ Normal(0, 1)
        y ~ Normal(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared" => osh,))
case("B06", "MethodError: Normal(::Vector, ::Float64)", :(begin
        t ~ Normal(0, 1)
        y ~ Normal(mvec .+ t, s)
    end); inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-element mean" => ope,))
case("B07", "invalid: the right-hand side is a Vector{Normal}", :(begin
        t ~ Normal(0, 1)
        y ~ Normal.(mvec .+ t, s)
    end); inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-element mean" => ope,))
case("B07b", "invalid: a 3-vector is not one draw of a univariate Normal", :(begin
        t ~ Normal(0, 1)
        y ~ Normal.(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared" => osh,))
dsh(v) = sum(ref_normal.(Y3, M, S))
dpe(v) = sum(ref_normal.(Y3, MVEC, S))
case("B08", "valid: shared", :(begin y .~ Normal.(m, s) end);
    inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared" => dsh,))
case("B08b", "valid: shared", :(begin y .~ Normal(m, s) end);
    inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared" => dsh,))
tsh(v) = ref_normal(v.t, 0, 1) + sum(ref_normal.(Y3, v.t, S))
case("B08c", "valid: shared", :(begin
        t ~ Normal(0, 1)
        y .~ Normal(t, s)
    end); inputs = (; s = S), obs = (; y = Y3), refs = ("shared" => tsh,))
case("B08d", "valid: shared", :(begin
        t ~ Normal(0, 1)
        y .~ Normal.(t, s)
    end); inputs = (; s = S), obs = (; y = Y3), refs = ("shared" => tsh,))
case("B08e", "valid: one Normal per element", :(begin y .~ Normal.(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-element mean" => dpe,))
case("B08f", "MethodError: Normal(::Vector, ::Float64)", :(begin y .~ Normal(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-element mean" => dpe,))
otr(v) = ref_normal(v.t, 0, 1) + sum(ref_truncnormal.(Y3, M + v.t, S, -10.0, 10.0))
case("B09", "valid: shared", :(begin
        t ~ Normal(0, 1)
        y .~ truncated.(Normal.(m + t, s), -10, 10)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared truncated" => otr,))
case("B09b", "valid: shared", :(begin
        t ~ Normal(0, 1)
        y .~ truncated(Normal(m + t, s), -10, 10)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared truncated" => otr,))
case("B09c", "valid: shared (a Normal object broadcasts as a scalar)", :(begin
        t ~ Normal(0, 1)
        y .~ truncated.(Normal(m + t, s), -10, 10)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared truncated" => otr,))
case("B09d", "valid: shared (Normal.(…) over numbers is one Normal)", :(begin
        t ~ Normal(0, 1)
        y .~ truncated(Normal.(m + t, s), -10, 10)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared truncated" => otr,))
case("B09e", "MethodError: truncated(::Vector{Normal}, …)", :(begin
        t ~ Normal(0, 1)
        y .~ truncated(Normal.(mvec .+ t, s), -10, 10)
    end); inputs = (; mvec = MVEC, s = S), obs = (; y = Y3))
osl(v) = ref_normal(v.t, 0, 1) + sum(ref_normal.(Y3[1:2], M + v.t, S))
case("B10", "valid: shared over the slice", :(begin
        t ~ Normal(0, 1)
        y[1:2] .~ Normal.(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared, 2 rows" => osl,))
case("B10b", "valid: shared over the slice", :(begin
        t ~ Normal(0, 1)
        y[1:2] .~ Normal(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared, 2 rows" => osl,))
case("B10c", "invalid: a 2-vector is not one draw of a univariate Normal", :(begin
        t ~ Normal(0, 1)
        y[1:2] ~ Normal(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared, 2 rows" => osl,))
os0(v) = ref_normal(v.t, 0, 1) + ref_normal(0.5, M + v.t, S)
case("B11", "valid: one draw", :(begin
        t ~ Normal(0, 1)
        y0 ~ Normal(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y0 = 0.5), refs = ("one draw" => os0,))
case("B11b", "valid: one draw (Normal.(…) over numbers is one Normal)", :(begin
        t ~ Normal(0, 1)
        y0 ~ Normal.(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y0 = 0.5), refs = ("one draw" => os0,))
case("B11c", "valid: one draw (broadcast over numbers)", :(begin
        t ~ Normal(0, 1)
        y0 .~ Normal(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y0 = 0.5), refs = ("one draw" => os0,))
case("B11d", "valid: one draw (broadcast over numbers)", :(begin
        t ~ Normal(0, 1)
        y0 .~ Normal.(m + t, s)
    end); inputs = (; m = M, s = S), obs = (; y0 = 0.5), refs = ("one draw" => os0,))
pks(v) = ref_normal(v.t, 0, 1) + sum(ref_poisson.(K3, exp(v.t)))
pkp(v) = ref_normal(v.t, 0, 1) + sum(ref_poisson.(K3, exp.(MU3 .+ v.t)))
case("B12", "valid: one Poisson per element", :(begin
        t ~ Normal(0, 1)
        k .~ Poisson.(exp.(lm .+ t))
    end); inputs = (; lm = MU3), obs = (; k = K3), refs = ("per-element rate" => pkp,))
case("B12b", "valid: shared", :(begin
        t ~ Normal(0, 1)
        k .~ Poisson.(exp(t))
    end); obs = (; k = K3), refs = ("shared rate" => pks,))
case("B12c", "valid: shared", :(begin
        t ~ Normal(0, 1)
        k .~ Poisson(exp(t))
    end); obs = (; k = K3), refs = ("shared rate" => pks,))
case("B12d", "MethodError: Poisson(::Vector)", :(begin
        t ~ Normal(0, 1)
        k .~ Poisson(exp.(lm .+ t))
    end); inputs = (; lm = MU3), obs = (; k = K3), refs = ("per-element rate" => pkp,))
case("B13", "valid: one Categorical, shared", :(begin
        w ~ Dirichlet([1.0, 1.0, 1.0])
        c .~ Categorical(w)
    end); obs = (; c = C3))
case("B13b", "MethodError: Categorical(::Float64)", :(begin
        w ~ Dirichlet([1.0, 1.0, 1.0])
        c .~ Categorical.(w)
    end); obs = (; c = C3))
case("B13c", "invalid: a 3-vector is not one draw of a Categorical", :(begin
        w ~ Dirichlet([1.0, 1.0, 1.0])
        c ~ Categorical(w)
    end); obs = (; c = C3))
case("B14", "valid: a 2-vector broadcasts along rows of a 2×3 response", :(begin
        t ~ Normal(0, 1)
        Y .~ Normal.(v2 .+ t, s)
    end); inputs = (; v2 = V2, s = S), obs = (; Y = Y23),
    refs = ("per-row mean (Julia)" => v -> ref_normal(v.t, 0, 1) + sum(ref_normal.(Y23, V2 .+ v.t, S)),))
case("B14b", "valid: a length-1 vector extends, shared", :(begin
        t ~ Normal(0, 1)
        y .~ Normal.(v1 .+ t, s)
    end); inputs = (; v1 = V1, s = S), obs = (; y = Y3), refs = ("shared" => osh,))
case("B14c", "DimensionMismatch: 3 against 2", :(begin
        t ~ Normal(0, 1)
        y .~ Normal.(v2 .+ t, s)
    end); inputs = (; v2 = V2, s = S), obs = (; y = Y3))
case("B14d", "valid: per-entry mean of a 2×3 response", :(begin
        t ~ Normal(0, 1)
        Y .~ Normal.(MM .+ t, s)
    end); inputs = (; MM, s = S), obs = (; Y = Y23),
    refs = ("per-entry mean" => v -> ref_normal(v.t, 0, 1) + sum(ref_normal.(Y23, MM .+ v.t, S)),))
bbs(v) = ref_normal(v.t, 0, 1) + sum(ref_bern.(B3, ref_logistic(v.t)))
bbp(v) = ref_normal(v.t, 0, 1) + sum(ref_bern.(B3, ref_logistic.(MU3 .+ v.t)))
case("B16", "valid: one Bernoulli per element", :(begin
        t ~ Normal(0, 1)
        b .~ Bernoulli.(logistic.(lm .+ t))
    end); inputs = (; lm = MU3), obs = (; b = B3), refs = ("per-element p" => bbp,))
case("B16b", "valid: shared", :(begin
        t ~ Normal(0, 1)
        b .~ Bernoulli(logistic(t))
    end); obs = (; b = B3), refs = ("shared p" => bbs,))
case("B16c", "valid: shared", :(begin
        t ~ Normal(0, 1)
        b .~ Bernoulli.(logistic(t))
    end); obs = (; b = B3), refs = ("shared p" => bbs,))
case("B16d", "MethodError: Bernoulli(::Vector)", :(begin
        t ~ Normal(0, 1)
        b .~ Bernoulli(logistic.(lm .+ t))
    end); inputs = (; lm = MU3), obs = (; b = B3), refs = ("per-element p" => bbp,))

# =============================================================================
# C. Scalar parameter, top level
# =============================================================================
ca(v) = ref_normal(v.a, M, S)
case("C01", "valid: one draw", :(begin a ~ Normal(m, s) end);
    inputs = (; m = M, s = S), refs = ("one draw" => ca,))
case("C02", "valid: one draw (Normal.(…) over numbers is one Normal)", :(begin a ~ Normal.(m, s) end);
    inputs = (; m = M, s = S), refs = ("one draw" => ca,))
case("C03", "valid: one draw (broadcast over numbers)", :(begin a .~ Normal(m, s) end);
    inputs = (; m = M, s = S), refs = ("one draw" => ca,))
case("C04", "valid: one draw (broadcast over numbers)", :(begin a .~ Normal.(m, s) end);
    inputs = (; m = M, s = S), refs = ("one draw" => ca,))
case("C04b", "valid with supplied scalar a: one draw", :(begin a .~ Normal.(m, s) end);
    inputs = (; m = M, s = S), obs = (; a = 0.2))
cav(v) = sum(ref_normal.(v.a, MVEC, S))
case("C05", "MethodError: Normal(::Vector, ::Float64)", :(begin a ~ Normal(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("a is 3 elements, per-element mean" => cav,))
case("C06", "invalid: the right-hand side is a Vector{Normal}", :(begin a ~ Normal.(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("a is 3 elements, per-element mean" => cav,))
case("C07", "valid only if a is a 3-array", :(begin a .~ Normal.(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("a is 3 elements, per-element mean" => cav,))
case("C07b", "valid with supplied a: one Normal per element", :(begin a .~ Normal.(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), obs = (; a = Y3))
case("C08", "MethodError: Normal(::Vector, ::Float64)", :(begin a .~ Normal(mvec, s) end);
    inputs = (; mvec = MVEC, s = S), refs = ("a is 3 elements, per-element mean" => cav,))

# =============================================================================
# D. Density factor on a definition
# =============================================================================
dfs(v) = ref_normal(v.a, 0, 1) + ref_normal(v.b, 0, 1) + ref_normal(v.a + v.b, M, S)
for (id, jl, st) in (
        ("D01", "valid: one draw", :(t2 ~ Normal(m, s))),
        ("D02", "valid: one draw (Normal.(…) over numbers is one Normal)", :(t2 ~ Normal.(m, s))),
        ("D03", "valid: one draw (broadcast over numbers)", :(t2 .~ Normal(m, s))),
        ("D04", "valid: one draw (broadcast over numbers)", :(t2 .~ Normal.(m, s))))
    case(id, jl, Expr(:block, :(a ~ Normal(0, 1)), :(b ~ Normal(0, 1)), :(t2 = a + b), st);
        inputs = (; m = M, s = S), refs = ("one factor" => dfs,))
end
dvp(v) = sum(ref_normal.(v.x, 0, 1)) + sum(ref_normal.(2 .* v.x, MVEC, S))
dvs(v) = sum(ref_normal.(v.x, 0, 1)) + sum(ref_normal.(2 .* v.x, M, S))
for (id, jl, st, ref) in (
        ("D05", "valid: one Normal per element", :(d .~ Normal.(mvec, s)), "per-element mean" => dvp),
        ("D06", "valid: shared", :(d .~ Normal(m, s)), "shared" => dvs),
        ("D07", "MethodError: Normal(::Vector, ::Float64)", :(d .~ Normal(mvec, s)), "per-element mean" => dvp),
        ("D08", "invalid: a 3-vector is not one draw of a univariate Normal", :(d ~ Normal(m, s)), "shared" => dvs),
        ("D09", "MethodError: Normal(::Vector, ::Float64)", :(d ~ Normal(mvec, s)), "per-element mean" => dvp),
        ("D10", "valid: shared", :(d .~ Normal.(m, s)), "shared" => dvs))
    case(id, jl, Expr(:block, :(x[1:3] .~ Normal.(0, 1)), :(d = x .* 2), st);
        inputs = (; m = M, s = S, mvec = MVEC), refs = (ref,))
end

# =============================================================================
# E. Multivariate laws and slices
# =============================================================================
ers(v) = sum(ref_mvn(v.B[i, :], MU3, S3) for i in 1:2)
erp(v) = sum(ref_mvn(v.B[i, :], MM[i, :], S3) for i in 1:2)
case("E01", "valid: one MvNormal, shared by every row",
    :(begin eachrow(B[1:2, 1:3]) .~ MvNormal(mu3, S3) end);
    inputs = (; mu3 = MU3, S3), refs = ("shared" => ers,))
case("E02", "valid: one MvNormal per row",
    :(begin eachrow(B[1:2, 1:3]) .~ MvNormal.(eachrow(MM), Ref(S3)) end);
    inputs = (; MM, S3), refs = ("per-row mean" => erp,))
case("E03", "valid: shared",
    :(begin eachrow(B[1:2, 1:3]) .~ MvNormal.(Ref(mu3), Ref(S3)) end);
    inputs = (; mu3 = MU3, S3), refs = ("shared" => ers,))
case("E04", "error: broadcasts MvNormal over the entries of mu3 and S3",
    :(begin eachrow(B[1:2, 1:3]) .~ MvNormal.(mu3, S3) end); inputs = (; mu3 = MU3, S3))
case("E05", "MethodError: MvNormal(::Generator/Slices, ::Matrix)",
    :(begin eachrow(B[1:2, 1:3]) .~ MvNormal(eachrow(MM), S3) end); inputs = (; MM, S3))
case("E06", "invalid: the rows are not one draw of an MvNormal",
    :(begin eachrow(B[1:2, 1:3]) ~ MvNormal(mu3, S3) end);
    inputs = (; mu3 = MU3, S3), refs = ("shared" => ers,))
ebv(v) = ref_mvn(v.b, MU3, S3)
case("E07", "valid: one joint draw", :(begin b[1:3] ~ MvNormal(mu3, S3) end);
    inputs = (; mu3 = MU3, S3), refs = ("joint" => ebv,), jvals = (; b = [0.47, -0.04, 0.81]))
case("E08", "invalid: each scalar element against a 3-variate law",
    :(begin b[1:3] .~ MvNormal(mu3, S3) end); inputs = (; mu3 = MU3, S3), refs = ("joint" => ebv,), jvals = (; b = [0.47, -0.04, 0.81]))
case("E09", "valid: one joint draw (a broadcast over Refs is one MvNormal)",
    :(begin b[1:3] ~ MvNormal.(Ref(mu3), Ref(S3)) end);
    inputs = (; mu3 = MU3, S3), refs = ("joint" => ebv,), jvals = (; b = [0.47, -0.04, 0.81]))
eoy(v) = ref_normal(v.t, 0, 1) + ref_mvn(Y3, MU3 .+ v.t, S3)
case("E10", "valid: one joint draw", :(begin
        t ~ Normal(0, 1)
        y ~ MvNormal(mu3 .+ t, S3)
    end); inputs = (; mu3 = MU3, S3), obs = (; y = Y3), refs = ("joint" => eoy,))
case("E10b", "invalid: each scalar element against a 3-variate law", :(begin
        t ~ Normal(0, 1)
        y .~ MvNormal(mu3 .+ t, S3)
    end); inputs = (; mu3 = MU3, S3), obs = (; y = Y3), refs = ("joint" => eoy,))
eor(v) = ref_normal(v.t, 0, 1) + sum(ref_mvn(Y23[i, :], MU3 .+ v.t, S3) for i in 1:2)
case("E11", "valid: one MvNormal, shared by every row", :(begin
        t ~ Normal(0, 1)
        eachrow(Y) .~ MvNormal(mu3 .+ t, S3)
    end); inputs = (; mu3 = MU3, S3), obs = (; Y = Y23), refs = ("shared" => eor,))
case("E11b", "valid: shared", :(begin
        t ~ Normal(0, 1)
        eachrow(Y) .~ MvNormal.(Ref(mu3 .+ t), Ref(S3))
    end); inputs = (; mu3 = MU3, S3), obs = (; Y = Y23), refs = ("shared" => eor,))
case("E11c", "valid: one MvNormal per row", :(begin
        t ~ Normal(0, 1)
        eachrow(Y) .~ MvNormal.(eachrow(MM .+ t), Ref(S3))
    end); inputs = (; MM, S3), obs = (; Y = Y23),
    refs = ("per-row mean" => v -> ref_normal(v.t, 0, 1) + sum(ref_mvn(Y23[i, :], MM[i, :] .+ v.t, S3) for i in 1:2),))
case("E12", "valid: one draw", :(begin phi ~ Dirichlet(alpha) end);
    inputs = (; alpha = [1.0, 2.0, 1.5]))
case("E12b", "invalid: each scalar element against a Dirichlet", :(begin phi .~ Dirichlet(alpha) end);
    inputs = (; alpha = [1.0, 2.0, 1.5]))
case("E12c", "valid: one Dirichlet, shared by every column",
    :(begin eachcol(P[1:3, 1:2]) .~ Dirichlet(alpha) end); inputs = (; alpha = [1.0, 2.0, 1.5]))
case("E12d", "valid: shared", :(begin eachcol(P[1:3, 1:2]) .~ Dirichlet.(Ref(alpha)) end);
    inputs = (; alpha = [1.0, 2.0, 1.5]), same = "E12c")
case("E12e", "MethodError: Dirichlet(::Float64)",
    :(begin eachcol(P[1:3, 1:2]) .~ Dirichlet.(alpha) end); inputs = (; alpha = [1.0, 2.0, 1.5]))
case("E13", "RKPPL's own constructor (no Distributions.jl counterpart)",
    :(begin c ~ Ordered(Normal(0, 1), 3) end))
case("E13b", "RKPPL's own constructor", :(begin eachrow(C[1:2, 1:3]) .~ Ordered(Normal(0, 1), 3) end))
case("E13c", "RKPPL's own constructor: over numbers a dotted call is the same call",
    :(begin eachrow(C[1:2, 1:3]) .~ Ordered.(Normal(0, 1), 3) end); same = "E13b")
case("E13d", "RKPPL's own constructor", :(begin eachrow(C[1:2, 1:3]) .~ Ordered.(Normal.(0, 1), 3) end);
    same = "E13b")
case("E14", "valid: one Multinomial per row", :(begin
        sx ~ Dirichlet([1.0, 1.0, 1.0])
        eachrow(hcat(c1, c2, c3)) .~ Multinomial.(5, Ref(sx))
    end); obs = (; c1 = [1, 2], c2 = [3, 0], c3 = [1, 3]))
case("E14b", "valid: one Multinomial, shared by every row", :(begin
        sx ~ Dirichlet([1.0, 1.0, 1.0])
        eachrow(hcat(c1, c2, c3)) .~ Multinomial(5, sx)
    end); obs = (; c1 = [1, 2], c2 = [3, 0], c3 = [1, 3]), same = "E14")

# =============================================================================
# F. `@plate` cells
# =============================================================================
mk_plate(range, stmts...) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :census),
    Expr(:for, range, Expr(:block, stmts...)))
fpe(v) = ref_normal(v.t, 0, 1) + sum(ref_normal.(Y3, MVEC .+ v.t, S))
fall(v) = ref_normal(v.t, 0, 1) + sum(ref_normal(Y3[i], MVEC[j] + v.t, S) for i in 1:3, j in 1:3)
for (id, jl, st) in (
        ("F01", "valid: one draw per iteration", :(y[i] ~ Normal(mvec[i] + t, s))),
        ("F02", "valid: one draw per iteration (Normal.(…) over numbers is one Normal)", :(y[i] ~ Normal.(mvec[i] + t, s))),
        ("F03", "valid: one draw per iteration (broadcast over numbers)", :(y[i] .~ Normal(mvec[i] + t, s))),
        ("F04", "valid: one draw per iteration (broadcast over numbers)", :(y[i] .~ Normal.(mvec[i] + t, s))),
        ("F05", "MethodError: Normal(::Vector, ::Float64)", :(y[i] ~ Normal(mvec .+ t, s))),
        ("F05b", "valid: y[i] scored against all 3 Normals (3 terms per iteration)", :(y[i] .~ Normal.(mvec .+ t, s))))
    case(id, jl, Expr(:block, :(t ~ Normal(0, 1)), mk_plate(:(i = eachindex(y)), st));
        inputs = (; mvec = MVEC, s = S), obs = (; y = Y3),
        refs = ("per-index mean" => fpe, "every y[i] against every mean" => fall))
end
case("F05c", "valid: a cell local, one draw per iteration", Expr(:block, :(t ~ Normal(0, 1)),
        mk_plate(:(i = eachindex(y)), :(loc = mvec[i] + t), :(y[i] ~ Normal(loc, s))));
    inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-index mean" => fpe,))
fth(v) = sum(ref_normal.(v.theta, M, S))
fthp(v) = sum(ref_normal.(v.theta, MVEC, S))
for (id, jl, st, ref) in (
        ("F06", "valid: one draw per iteration", :(theta[i] ~ Normal(m, s)), "shared" => fth),
        ("F07", "valid: one draw per iteration (Normal.(…) over numbers is one Normal)", :(theta[i] ~ Normal.(m, s)), "shared" => fth),
        ("F08", "valid: one draw per iteration (broadcast over numbers)", :(theta[i] .~ Normal(m, s)), "shared" => fth),
        ("F09", "valid: one draw per iteration (broadcast over numbers)", :(theta[i] .~ Normal.(m, s)), "shared" => fth),
        ("F10", "valid: one draw per iteration, its own mean", :(theta[i] ~ Normal(mvec[i], s)), "per-index mean" => fthp),
        ("F11", "MethodError: Normal(::Vector, ::Float64)", :(theta[i] ~ Normal(mvec, s)), "per-index mean" => fthp),
        ("F11b", "valid: theta[i] is a 3-array per iteration", :(theta[i] .~ Normal.(mvec, s)), "per-index mean" => fthp))
    case(id, jl, Expr(:block, mk_plate(:(i = 1:3), st));
        inputs = (; m = M, s = S, mvec = MVEC), refs = (ref,))
end
rsh(v) = ref_normal(v.t, 0, 1) + sum(sum(ref_normal.(YY[i], MU2[i] + v.t, S)) for i in 1:2)
rpe(v) = ref_normal(v.t, 0, 1) + sum(sum(ref_normal.(YY[i], MMR[i] .+ v.t, S)) for i in 1:2)
for (id, jl, st, ref) in (
        ("F12", "valid: shared within the cell", :(yy[i] .~ Normal.(mu2[i] + t, s)), "one mean per cell" => rsh),
        ("F12b", "valid: shared within the cell", :(yy[i] .~ Normal(mu2[i] + t, s)), "one mean per cell" => rsh),
        ("F12c", "invalid: a vector is not one draw of a univariate Normal", :(yy[i] ~ Normal(mu2[i] + t, s)), "one mean per cell" => rsh),
        ("F12d", "valid: one Normal per entry", :(yy[i] .~ Normal.(mm[i] .+ t, s)), "one mean per entry" => rpe),
        ("F12e", "MethodError: Normal(::Vector, ::Float64)", :(yy[i] .~ Normal(mm[i] .+ t, s)), "one mean per entry" => rpe),
        ("F12f", "MethodError: Normal(::Vector, ::Float64)", :(yy[i] ~ Normal(mm[i] .+ t, s)), "one mean per entry" => rpe),
        ("F12g", "invalid: the right-hand side is a Vector{Normal}", :(yy[i] ~ Normal.(mm[i] .+ t, s)), "one mean per entry" => rpe))
    case(id, jl, Expr(:block, :(t ~ Normal(0, 1)), mk_plate(:(i = eachindex(yy)), st));
        inputs = (; mu2 = MU2, mm = MMR, s = S), obs = (; yy = YY), refs = (ref,))
end
lpe(v) = sum(sum(ref_normal.(v.v[i], MMR[i], S)) for i in 1:2)
for (id, jl, st) in (
        ("F13", "valid: one Normal per entry of the cell's array", :(v[i] .~ Normal.(mm[i], s))),
        ("F13b", "MethodError: Normal(::Vector, ::Float64)", :(v[i] .~ Normal(mm[i], s))),
        ("F13c", "MethodError: Normal(::Vector, ::Float64)", :(v[i] ~ Normal(mm[i], s))),
        ("F13d", "invalid: the right-hand side is a Vector{Normal}", :(v[i] ~ Normal.(mm[i], s))))
    case(id, jl, Expr(:block, mk_plate(:(i = eachindex(mm)), st));
        inputs = (; mm = MMR, s = S), refs = ("one mean per entry" => lpe,))
end
case("F14", "valid (the standing point's approved form): 4 standard normals per iteration",
    Expr(:block, mk_plate(:(i = 1:2), :(z[i, 1:4] .~ Normal.(0, 1))));
    jvals = (; z = [0.1 0.2 0.3 0.4; -0.1 -0.2 -0.3 -0.4]))
case("F14b", "valid: 4 standard normals per iteration, a cell-local array",
    Expr(:block, mk_plate(:(i = 1:2), :(z[1:4] .~ Normal.(0, 1))));
    jvals = (; z = [0.1, 0.2, 0.3, 0.4]))
case("F14c", "MethodError: Normal(::Vector, ::Int) (the standing point's disapproved form)",
    Expr(:block, mk_plate(:(i = 1:2), :(z[i] ~ Normal(zeros(4), 1))));
    jvals = (; z = [[0.1, 0.2, 0.3, 0.4], [-0.1, -0.2, -0.3, -0.4]]))
case("F14d", "MethodError: Normal(::Vector, ::Int)",
    Expr(:block, mk_plate(:(i = 1:2), :(z ~ Normal(zeros(4), 1))));
    jvals = (; z = [0.1, 0.2, 0.3, 0.4]))

# =============================================================================
# G. `@scan`
# =============================================================================
mk_scan(seed, step) = Expr(:macrocall, Symbol("@scan"), LineNumberNode(1, :census),
    Expr(:block, seed, Expr(:for, :(t = 2:T), Expr(:block, step, :(u[t] = phi * u[t - 1] + eps)))))
for (id, jl, seed, step) in (
        ("G01", "valid", :(u[1] ~ Normal(0, 1)), :(eps ~ Normal(0, 1))),
        ("G02", "valid (Normal.(…) over numbers is one Normal)", :(u[1] ~ Normal.(0, 1)), :(eps ~ Normal(0, 1))),
        ("G03", "valid (Normal.(…) over numbers is one Normal)", :(u[1] ~ Normal(0, 1)), :(eps ~ Normal.(0, 1))),
        ("G04", "valid (broadcast over numbers)", :(u[1] ~ Normal(0, 1)), :(eps .~ Normal(0, 1))),
        ("G05", "valid (broadcast over numbers)", :(u[1] .~ Normal.(0, 1)), :(eps .~ Normal.(0, 1))))
    case(id, jl, Expr(:block, :(phi ~ Normal(0, 1)), mk_scan(seed, step), :(y .~ Normal.(u, s)));
        inputs = (; T = 3, s = S), obs = (; y = Y3), same = id == "G01" ? nothing : "G01")
end

# =============================================================================
# H. Caller-owned laws
# =============================================================================
hsh(v) = ref_normal(v.a, 0, 1) + sum(ref_normal.(Y3, v.a, 1.0))
case("H01", "valid: shared", :(begin
        a ~ Normal(0, 1)
        y .~ LogDensity.(normal_lpdf, a)
    end); obs = (; y = Y3), refs = ("shared" => hsh,))
case("H02", "valid if the object broadcasts as a scalar: shared", :(begin
        a ~ Normal(0, 1)
        y .~ LogDensity(normal_lpdf, a)
    end); obs = (; y = Y3), refs = ("shared" => hsh,))
hms(v) = ref_normal(v.a, 0, 1) + sum(ref_normal.(Y3, v.a, S))
hmp(v) = ref_normal(v.a, 0, 1) + sum(ref_normal.(Y3, MVEC .+ v.a, S))
case("H03", "valid: one object per element", :(begin
        a ~ Normal(0, 1)
        y .~ MyNormal.(mvec .+ a, s)
    end); inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-element mean" => hmp,))
case("H04", "valid if the object broadcasts as a scalar: shared", :(begin
        a ~ Normal(0, 1)
        y .~ MyNormal(a, s)
    end); inputs = (; s = S), obs = (; y = Y3), refs = ("shared" => hms,))
case("H05", "valid: shared", :(begin
        a ~ Normal(0, 1)
        y .~ MyNormal.(a, s)
    end); inputs = (; s = S), obs = (; y = Y3), refs = ("shared" => hms,))
case("H06", "one object holding the whole vector; each y[i] then scored against a vector mean",
    :(begin
        a ~ Normal(0, 1)
        y .~ MyNormal(mvec .+ a, s)
    end); inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-element mean" => hmp,))


# =============================================================================
# K. One statement, different kinds of argument (data, parameter, definition)
# =============================================================================
const P3 = [0.2, 0.3, 0.5]
ref_cat(c, p) = sum(log.(p[c]))
kcp(v) = ref_cat(C3, P3)
case("K01", "valid: one Categorical, shared (probabilities are data)",
    :(begin c .~ Categorical(p) end); inputs = (; p = P3), obs = (; c = C3),
    refs = ("shared, data p" => kcp,))
case("K02", "valid: one Categorical, shared (probabilities are a definition)", :(begin
        q = p .* 1
        c .~ Categorical(q)
    end); inputs = (; p = P3), obs = (; c = C3), refs = ("shared, data p" => kcp,))
case("K03", "valid: shared (Ref marks the shared vector)",
    :(begin c .~ Categorical.(Ref(p)) end); inputs = (; p = P3), obs = (; c = C3),
    refs = ("shared, data p" => kcp,))
case("K04", "valid: shared (Ref marks the shared vector; probabilities are a parameter)", :(begin
        w ~ Dirichlet([1.0, 1.0, 1.0])
        c .~ Categorical.(Ref(w))
    end); obs = (; c = C3))
case("K05", "valid: one draw per iteration from the shared Categorical (data p)",
    Expr(:block, mk_plate(:(i = eachindex(c)), :(c[i] ~ Categorical(p))));
    inputs = (; p = P3), obs = (; c = C3), refs = ("shared, data p" => kcp,))
case("K05b", "valid: one draw per iteration from the shared Categorical (parameter w)",
    Expr(:block, :(w ~ Dirichlet([1.0, 1.0, 1.0])),
        mk_plate(:(i = eachindex(c)), :(c[i] ~ Categorical(w)))); obs = (; c = C3))
case("K06", "valid: one joint draw (mean is data)", :(begin y ~ MvNormal(mu3, S3) end);
    inputs = (; mu3 = MU3, S3), obs = (; y = Y3), refs = ("joint" => v -> ref_mvn(Y3, MU3, S3),))
case("K06b", "valid: one joint draw (mean is a declared array)", :(begin
        mu[1:3] .~ Normal.(0, 1)
        y ~ MvNormal(mu, S3)
    end); inputs = (; S3), obs = (; y = Y3),
    refs = ("joint" => v -> sum(ref_normal.(v.mu, 0, 1)) + ref_mvn(Y3, v.mu, S3),))
case("K07", "valid if a distribution object broadcasts as a scalar: shared by every row (data only)",
    :(begin eachrow(Y) .~ MvNormal(mu3, S3) end); inputs = (; mu3 = MU3, S3), obs = (; Y = Y23),
    refs = ("shared" => v -> sum(ref_mvn(Y23[i, :], MU3, S3) for i in 1:2),))
case("K08", "valid: one draw (concentration is a declared array)", :(begin
        a3[1:3] .~ Exponential.(1)
        phi ~ Dirichlet(a3)
    end); jvals = (; a3 = [1.0, 2.0, 1.5]))
case("K09", "valid: one Multinomial per row (probabilities are data)", :(begin
        eachrow(hcat(c1, c2, c3)) .~ Multinomial.(5, Ref(p))
    end); inputs = (; p = P3), obs = (; c1 = [1, 2], c2 = [3, 0], c3 = [1, 3]))
kmu(v) = sum(ref_normal.(v.mu, 0, 1)) + sum(ref_normal.(Y3, v.mu, S))
case("K10", "valid: one Normal per element (mean is a declared array)", :(begin
        mu[1:3] .~ Normal.(0, 1)
        y .~ Normal.(mu, s)
    end); inputs = (; s = S), obs = (; y = Y3), refs = ("per-element mean mu" => kmu,))
case("K10b", "MethodError: Normal(::Vector, ::Float64)", :(begin
        mu[1:3] .~ Normal.(0, 1)
        y .~ Normal(mu, s)
    end); inputs = (; s = S), obs = (; y = Y3), refs = ("per-element mean mu" => kmu,))

# =============================================================================
# R. The strict Distributions.jl spelling of a shared distribution object
# =============================================================================
case("R01", "valid: Ref shares the one MvNormal with every row",
    :(begin eachrow(B[1:2, 1:3]) .~ Ref(MvNormal(mu3, S3)) end);
    inputs = (; mu3 = MU3, S3), refs = ("shared" => ers,))
case("R02", "valid: Ref shares the one Normal", :(begin x[1:3] .~ Ref(Normal(m, s)) end);
    inputs = (; m = M, s = S), refs = ("shared" => sh,))
case("R03", "valid: Ref shares the one Normal", :(begin
        t ~ Normal(0, 1)
        y .~ Ref(Normal(m + t, s))
    end); inputs = (; m = M, s = S), obs = (; y = Y3), refs = ("shared" => osh,))

# =============================================================================
# X. Forms the lowering code suggested would slip past its own checks
#    (read from `surface.jl`; each one is settled here by a run)
# =============================================================================
vecfun(s) = [s, 2s, 3s]
case("X01", "MethodError: Normal(::Vector, ::Float64)", :(begin x[1:3] .~ Normal(zeros(3), s) end);
    inputs = (; s = S), refs = ("per-element mean 0" => v -> sum(ref_normal.(v.x, 0.0, S)),))
case("X02", "MethodError: Normal(::Vector, ::Float64) (the mean is a function's vector result)",
    :(begin x[1:3] .~ Normal(vecfun(s), s) end); inputs = (; s = S),
    refs = ("per-element mean [s, 2s, 3s]" => v -> sum(ref_normal.(v.x, vecfun(S), S)),))
const LO3 = [-1.0, -2.0, -3.0]
xlo(v) = sum(ref_truncnormal.(v.x, 0.0, S, LO3, Inf))
case("X03", "MethodError: truncated(::Normal, ::Vector, ::Float64)",
    :(begin x[1:3] .~ truncated(Normal(0, s), lo, Inf) end); inputs = (; s = S, lo = LO3),
    refs = ("per-element lower bound" => xlo,), jvals = (; x = [0.47, 0.04, 0.81]))
case("X03b", "valid: one truncated Normal per element",
    :(begin x[1:3] .~ truncated.(Normal.(0, s), lo, Inf) end); inputs = (; s = S, lo = LO3),
    refs = ("per-element lower bound" => xlo,), jvals = (; x = [0.47, 0.04, 0.81]))
case("X04", "valid: shared (Ref marks the shared mean)", :(begin x[1:3] .~ Normal.(Ref(m), s) end);
    inputs = (; m = M, s = S), refs = ("shared" => sh,))
case("X05", "MethodError: Normal(::Vector, ::Float64)", :(begin
        z[1:3] .~ Normal.(0, 1)
        y0 ~ Normal(z, s)
    end); inputs = (; s = S), obs = (; y0 = 0.5))
case("X06", "MethodError: logistic(::Vector)", :(begin b .~ Bernoulli.(logistic(lm)) end);
    inputs = (; lm = MU3), obs = (; b = B3),
    refs = ("per-element p" => v -> sum(ref_bern.(B3, ref_logistic.(MU3))),))
xzi(v) = sum(ref_normal.(v.z, 0, 1)) + sum(ref_normal.(Y3, v.z, S))
case("X07", "MethodError: Normal(::Vector, ::Float64)", Expr(:block, :(z[1:3] .~ Normal.(0, 1)),
        mk_plate(:(i = eachindex(y)), :(y[i] ~ Normal(z, s))));
    inputs = (; s = S), obs = (; y = Y3), refs = ("per-index mean z[i]" => xzi,))
case("X08", "MethodError: Normal(::Vector, ::Float64)", Expr(:block, :(mdef = mvec .* 1),
        mk_plate(:(i = 1:3), :(theta[i] ~ Normal(mdef, s))));
    inputs = (; mvec = MVEC, s = S), refs = ("per-index mean" => fthp,))
const G3 = [1, 2, 1]
xlv(v) = sum(ref_normal.(v.c, M, S)) + sum(ref_normal.(Y3, v.c[G3], S))
xlp(v) = sum(ref_normal.(v.c, V2, S)) + sum(ref_normal.(Y3, v.c[G3], S))
for (id, jl, st, ref) in (
        ("X09", "valid: one draw per level", :(c[k] ~ Normal(m, s)), "shared" => xlv),
        ("X09b", "valid: one draw per level (Normal.(…) over numbers is one Normal)", :(c[k] ~ Normal.(m, s)), "shared" => xlv),
        ("X09c", "MethodError: Normal(::Vector, ::Float64)", :(c[k] ~ Normal(v2, s)), "per-level mean" => xlp),
        ("X09d", "valid: one draw per level, its own mean", :(c[k] ~ Normal(v2[k], s)), "per-level mean" => xlp))
    case(id, jl, Expr(:block, mk_plate(:(k = levels(g)), st), :(y .~ Normal.(c[g], s)));
        inputs = (; g = G3, m = M, s = S, v2 = V2), obs = (; y = Y3), refs = (ref,),
        jvals = (; c = [0.2, -0.1]))
end
case("X10", "MethodError: no logpdf of a Vector of objects", :(begin
        a ~ Normal(0, 1)
        y ~ MyNormal.(mvec .+ a, s)
    end); inputs = (; mvec = MVEC, s = S), obs = (; y = Y3), refs = ("per-element mean" => hmp,))

# =============================================================================
# J. Joint responses over several columns
# =============================================================================
const Y1 = [0.5, 0.1, -0.4]
const Y2 = [1.2, -0.7, 0.3]
const MU1 = [0.2, -0.3, 0.5]
const MU2B = [1.0, 0.0, -1.0]
const L2 = [1.0 0.0; 0.5 1.2]
jrow(v) = ref_normal(v.t, 0, 1) +
    sum(ref_mvn([Y1[i], Y2[i]], [MU1[i] + v.t, MU2B[i]], L2 * L2') for i in 1:3)
case("J01", "MethodError: an MvNormal's mean is a vector of numbers, not of vectors", :(begin
        t ~ Normal(0, 1)
        m1 = mu1 .+ t
        [y1, y2] ~ MvNormalCholesky([m1, mu2], L)
    end); inputs = (; mu1 = MU1, mu2 = MU2B, L = L2), obs = (; y1 = Y1, y2 = Y2),
    refs = ("one bivariate normal per row" => jrow,))
case("J02", "valid: one bivariate normal per row", :(begin
        t ~ Normal(0, 1)
        m1 = mu1 .+ t
        eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(m1, mu2)), Ref(L))
    end); inputs = (; mu1 = MU1, mu2 = MU2B, L = L2), obs = (; y1 = Y1, y2 = Y2),
    refs = ("one bivariate normal per row" => jrow,))

# The joint response as RKPPL's corpus writes it (`43_correlated_outcomes.jl`):
# its factor must be `scales .* LKJCholesky factor`, so J01 and J02 above are
# refused for their data `L` before the question is reached. J03 and J04 are
# the same two statements over a declared factor. Their Julia reading is that
# of J01 and J02: the last statement is what differs, and it is the same.
# From ReactiveKernelsPPL 0.1.299 the vector target of J01 and J03 is itself
# refused (`joint_refusal_evaluation.log`), and J02 has lowered as a general
# row density since 0.1.291.
jdecl = (:(t ~ Normal(0, 1)), :(m1 = mu1 .+ t), :(L_scales[1:2] .~ Exponential.(1.0)),
    :(L_L_corr ~ LKJCholesky(2, 2.0)), :(L = L_scales .* L_L_corr))
case("J03", "as J01: MethodError, an MvNormal's mean is a vector of numbers",
    Expr(:block, jdecl..., :([y1, y2] ~ MvNormalCholesky([m1, mu2], L)));
    inputs = (; mu1 = MU1, mu2 = MU2B), obs = (; y1 = Y1, y2 = Y2))
case("J04", "as J02: valid, one bivariate normal per row",
    Expr(:block, jdecl..., :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(m1, mu2)), Ref(L))));
    inputs = (; mu1 = MU1, mu2 = MU2B), obs = (; y1 = Y1, y2 = Y2))
case("F14e", "valid: 4 standard normals per iteration (size from the argument)",
    Expr(:block, mk_plate(:(i = 1:2), :(z[i] .~ Normal.(zeros(4), 1))));
    jvals = (; z = [[0.1, 0.2, 0.3, 0.4], [-0.1, -0.2, -0.3, -0.4]]))

# =============================================================================
# P. Julia's literal power in a model's values (reported by the `@kernel` lane,
#    ReactiveKernels:wren:kernel-broadcast, 2026-11-30): `x .^ -1` and `x ^ -1`
#    on integers are `inv`-based in Julia (`Base.literal_pow`), so `[2, 4] .^ -1`
#    is `[0.5, 0.25]` and `2 ^ -1` is `0.5`, where a non-literal `2 ^ n` with
#    `n = -1` raises `DomainError`.
# =============================================================================
const N3 = [2, 4, 5]
case("P01", "valid: [2, 4, 5] .^ -1 is [0.5, 0.25, 0.2]", :(begin y .~ Normal.(n .^ -1, s) end);
    inputs = (; n = N3, s = S), obs = (; y = Y3),
    refs = ("literal power" => v -> sum(ref_normal.(Y3, 1 ./ N3, S)),))
case("P02", "valid: the same through a named definition", :(begin
        r = n .^ -1
        y .~ Normal.(r, s)
    end); inputs = (; n = N3, s = S), obs = (; y = Y3),
    refs = ("literal power" => v -> sum(ref_normal.(Y3, 1 ./ N3, S)),))
case("P03", "valid: 2 ^ -1 is 0.5", :(begin y0 ~ Normal(k ^ -1, s) end);
    inputs = (; k = 2, s = S), obs = (; y0 = 0.5),
    refs = ("literal power" => v -> ref_normal(0.5, 0.5, S),))
case("P04", "valid: the power is evaluated beside a parameter", :(begin
        t ~ Normal(0, 1)
        y .~ Normal.(t .* n .^ -1, s)
    end); inputs = (; n = N3, s = S), obs = (; y = Y3),
    refs = ("literal power" => v -> ref_normal(v.t, 0, 1) + sum(ref_normal.(Y3, v.t ./ N3, S)),))
case("P05", "valid: scalar literal power beside a parameter", :(begin
        t ~ Normal(0, 1)
        y0 ~ Normal(t * (k ^ -1), s)
    end); inputs = (; k = 2, s = S), obs = (; y0 = 0.5),
    refs = ("literal power" => v -> ref_normal(v.t, 0, 1) + ref_normal(0.5, v.t / 2, S),))
case("P06", "valid: scalar literal power through a definition", :(begin
        r = k ^ -1
        y0 ~ Normal(r, s)
    end); inputs = (; k = 2, s = S), obs = (; y0 = 0.5),
    refs = ("literal power" => v -> ref_normal(0.5, 0.5, S),))
case("P07", "DomainError: a negative integer input is not a literal exponent", :(begin
        y0 ~ Normal(k ^ power, s)
    end); inputs = (; k = 2, power = -1, s = S), obs = (; y0 = 0.5))
case("P08", "DomainError: a broadcast negative integer input is not a literal exponent", :(begin
        y .~ Normal.(n .^ power, s)
    end); inputs = (; n = N3, power = -1, s = S), obs = (; y = Y3))
