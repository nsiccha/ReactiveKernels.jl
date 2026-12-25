# One density of each kind of law, with everything that a gradient can be taken
# in read from `q`. The laws compute with 64 bits.

using ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: DistributionKernelSources as D,
    normal, poisson, binomial, bernoulli, gamma, beta, exponential, lognormal, student_t, cauchy, laplace,
    logistic, geometric, weibull, negative_binomial, inverse_gamma, beta_binomial, loggamma, logbeta
import SpecialFunctions, LogExpFunctions

const V = Vector{Float64}

@kernel special_functions(q::V, y::Float64) = begin
    lp = SpecialFunctions.loggamma(q[1]) + SpecialFunctions.erf(q[2]) * SpecialFunctions.erfc(q[1]) +
        SpecialFunctions.digamma(q[1]) + SpecialFunctions.logbeta(q[1], q[2]) +
        LogExpFunctions.log1pexp(q[1] * y) + LogExpFunctions.logistic(q[2]) + LogExpFunctions.logit(q[2] / 10)
end
@kernel of_normal(q::V, y::Float64) = begin
    lp = normal(q[1], q[2]).logpdf(y)
end
@kernel of_normal_log_scale(q::V, y::Float64) = begin
    lp = normal(; location = q[1], log_scale = q[2]).logpdf(y)
end
@kernel of_poisson(q::V, y::Int) = begin
    lp = poisson(q[1]).logpdf(y)
end
@kernel of_poisson_log_rate(q::V, y::Int) = begin
    lp = poisson(; log_rate = q[1]).logpdf(y)
end
@kernel of_binomial(q::V, y::Int) = begin
    lp = binomial(7, q[2] / 10).logpdf(y)
end
@kernel of_binomial_logit(q::V, y::Int) = begin
    lp = binomial(; n = 7, logit = q[1] - q[2]).logpdf(y)
end
@kernel of_bernoulli_logit(q::V, y::Bool) = begin
    lp = bernoulli(; logit = q[1] - q[2]).logpdf(y)
end
@kernel of_gamma(q::V, y::Float64) = begin
    lp = gamma(q[1], q[2]).logpdf(y)
end
@kernel of_beta(q::V, y::Float64) = begin
    lp = beta(q[1], q[2]).logpdf(y)
end
@kernel of_exponential(q::V, y::Float64) = begin
    lp = exponential(q[1]).logpdf(y) * q[2]
end
@kernel of_lognormal(q::V, y::Float64) = begin
    lp = lognormal(q[1], q[2]).logpdf(y)
end
@kernel of_student_t(q::V, y::Float64) = begin
    lp = student_t(3.0 + q[1], q[1], q[2]).logpdf(y)
end
@kernel of_cauchy(q::V, y::Float64) = begin
    lp = cauchy(q[1], q[2]).logpdf(y)
end
@kernel of_laplace(q::V, y::Float64) = begin
    lp = laplace(q[1], q[2]).logpdf(y)
end
@kernel of_logistic(q::V, y::Float64) = begin
    lp = logistic(q[1], q[2]).logpdf(y)
end
@kernel of_weibull(q::V, y::Float64) = begin
    lp = weibull(q[1], q[2]).logpdf(y)
end
@kernel of_negative_binomial(q::V, y::Int) = begin
    lp = negative_binomial(q[1], q[2] / 10).logpdf(y)
end
@kernel of_inverse_gamma(q::V, y::Float64) = begin
    lp = inverse_gamma(q[1], q[2]).logpdf(y)
end
@kernel of_beta_binomial(q::V, y::Int) = begin
    lp = beta_binomial(7, q[1], q[2]).logpdf(y)
end
@kernel of_normal_logcdf(q::V, y::Float64) = begin
    lp = normal(q[1], q[2]).logcdf(y)
end
@kernel of_normal_logccdf(q::V, y::Float64) = begin
    lp = normal(q[1], q[2]).logccdf(y)
end
# A law inside an ordinary function, and one that is handed to a function.
normal_score(y, m, s) = normal(; location = m, log_scale = s).logpdf(y)
poisson_score(y, eta) = poisson(; log_rate = eta).logpdf(y)
by_position(y, m, s) = (law = normal(m, s); law.logpdf(y) + law.logcdf(y) * law.location)
score(law, y) = law.logpdf(y) * law.scale
@kernel keyword_law_in_a_helper(q::V, y::Float64) = begin
    lp = normal_score(y, q[1], q[2])
end
@kernel law_in_a_helper(q::V, y::Float64) = begin
    lp = by_position(y, q[1], q[2])
end
@kernel count_law_in_a_helper(q::V, y::Int) = begin
    lp = poisson_score(y, q[1]) * q[2]
end
@kernel law_as_an_argument(q::V, y::Float64) = begin
    lp = score(normal(q[1], q[2]), y)
end
@kernel normal_dotted(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(normal_score.(y, X * q, q[1]))
end
@kernel normal_dotted_scales(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(normal_score.(y, q[1], exp.(X * q)))
end
@kernel normal_in_cells(q::V, X::Matrix{Float64}, y::V) = begin
    mu = X * q
    cells = plate(y, mu) do yi, mi
        normal_score(yi, mi, q[1])
    end
    lp = sum(cells)
end
all_of(y, m, s) = sum(normal(m, s).logpdf.(y))
@kernel method_with_a_dot(q::V, X::Matrix{Float64}, y::V) = begin
    lp = all_of(y, q[1], q[2])
end
# One scale for all rows: its logarithm is taken once, and not at all without a row.
logged(y, s) = y * log(s)
@kernel log_of_one_scale(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(logged.(y, q[2])) * q[1]
end
scaled_log(a, b, s) = a * b * log(s)
@kernel log_beside_a_matrix(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(scaled_log.(y, X, q[2])) * q[1]
end
positive_only(y, s) = s > 0 ? y * log(s) : throw(DomainError(s, "the scale must be positive"))
@kernel scale_is_checked(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(positive_only.(y, q[2])) * q[1]
end
# The scale is written there, so whether it is 0 is known when the gradient is written.
@kernel normal_of_a_line(q::V, X::Matrix{Float64}, y::V) = begin
    x = X[:, 1]
    @plate for i in eachindex(y)
        cells[i] = normal(q[1] + q[2] * x[i], 0.8).logpdf(y[i])
    end
    lp::Float64 = sum(cells)
end
line_row(y, eta) = normal(eta, 0.8).logpdf(y)
@kernel normal_of_a_line_dotted(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(line_row.(y, q[1] .+ q[2] .* X[:, 1]))
end
# `loggamma(n + 1)` of the fixed `n` is the same for all rows.
@kernel binomial_of_a_line(q::V, X::Matrix{Float64}, y::Vector{Int}) = begin
    x = X[:, 1]
    @plate for i in eachindex(y)
        cells[i] = binomial(; n = 7, logit = q[1] + q[2] * x[i]).logpdf(y[i])
    end
    lp::Float64 = sum(cells)
end
halved(x) = x / 2
@kernel of_an_own_constant(q::V, y::Float64) = begin
    lp = q[1] * halved(0.8) * y
end
# Functions of Julia's that hold one of the author's.
const HALVED_SIZE = abs ∘ halved
scaled(s, x) = s * x / 4
const SCALED_BY_TWO = Base.Fix1(scaled, 2.0)
is_small(x) = x < 1
const NOT_SMALL = !is_small
@kernel of_an_own_function_held(q::V, y::Float64) = begin
    lp = q[1] * SCALED_BY_TWO(0.8) * y
end
@kernel of_an_own_question(q::V, y::Float64) = begin
    lp = q[1] * (NOT_SMALL(0.8) ? 0.2 : 0.4) * y
end
# The gradient flows through this one.
bent(x) = x^2
@kernel of_an_own_slope(q::V, y::Float64) = begin
    lp = bent(q[1]) * y
end
@kernel of_an_own_function_inside(q::V, y::Float64) = begin
    lp = q[1] * HALVED_SIZE(0.8) * y
end
# Julia's own `==` and `*` ask the author's methods here.
struct OwnNumber <: Real
    x::Float64
end
Base.promote_rule(::Type{OwnNumber}, ::Type{Int}) = OwnNumber
Base.convert(::Type{OwnNumber}, x::Int) = OwnNumber(x)
Base.:(==)(a::OwnNumber, b::OwnNumber) = a.x == b.x
const OWN_ZERO = OwnNumber(0.0)
@kernel of_an_own_number(q::V, y::Float64) = begin
    lp = q[1] * (OWN_ZERO == 0 ? 0.4 : 0.2) * y
end
Base.@irrational own_ratio 0.2 big(0.2)
@kernel of_an_own_irrational(q::V, y::Float64) = begin
    lp = q[1] * (2 * own_ratio) * y
end
# A rule of the author's own, with a function in it that can be defined again.
@kernel own_rule_graph(x::Float64) = begin
    y::Float64 = halved(x)^2
    dy_dx::Float64 = halved(x)
    return y, dy_dx
end
const own_rule = ReactiveKernels.scalar_derivative_rule(own_rule_graph; primal = :y, partials = (x = :dy_dx,), name = :own_rule)
# Helpers that do more with the log densities than add them up. Julia does not know their type there.
weighted(y, m, s, w) = sum(w .* normal(m, s).logpdf.(y))
row_of(y, m, s) = normal(m, s).logpdf(y)
weighted_rows(y, m, s, w) = sum(w .* row_of.(y, m, s))
@kernel weighted_in_a_helper(q::V, X::Matrix{Float64}, y::V) = begin
    lp = weighted(y, q[1], q[2], X[:, 1])
end
@kernel rows_weighted_in_a_helper(q::V, X::Matrix{Float64}, y::V) = begin
    lp = weighted_rows(y, q[1], q[2], X[:, 1])
end
@kernel squares_in_a_helper(q::V, X::Matrix{Float64}, y::V) = begin
    lp = squares_of(y, q[1], q[2])
end
squares_of(y, m, s) = (cells = normal(m, s).logpdf.(y); sum(abs2.(cells)))
# Both calls throw, in an arm that is not taken for a small `q[1]`.
@kernel throws_if_taken(q::V, y::Float64) = begin
    lp = q[1] > 100 ? q[1] * log(-1.0) + loggamma(-0.5) : q[1] * q[2] * y
end
# The scale is a number of the data: all rows share the law's question whether it is 0.
row_with_scale(y, eta, s) = normal(eta, s).logpdf(y)
@kernel normal_with_a_known_scale(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(row_with_scale.(y, q[1] .+ q[2] .* X[:, 1], abs(sum(X)) + 0.5))
end
one_of_two(y, x, s) = s > 0 ? y * s : y
@kernel reads_one_of_two(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(one_of_two.(y, X, q[2])) * q[1]
end
# One law for all rows, in a helper: summed, weighted and over a matrix.
law_of_all(y, m, s) = sum(normal(m, s).logpdf.(y))
@kernel normal_for_all(q::V, X::Matrix{Float64}, y::V) = begin
    lp = law_of_all(y, q[1], q[2])
end
@kernel normal_for_all_weighted(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(cos.(y) .* normal(q[1], q[2]).logpdf.(y))
end
@kernel normal_for_all_in_steps(q::V, X::Matrix{Float64}, y::V) = begin
    cells = normal(q[1], q[2]).logpdf.(y)
    total = sum(cells)
    lp = 2 * total
end
# The names of a helper: one is read once, one twice, and one has a second name.
sum_of_named(y, m, s) = (cells = normal(m, s).logpdf.(y); sum(cells))
sum_of_two_names(y, m, s) = (cells = row_with_scale.(y, m, s); same = cells; sum(same) + 0.5 * sum(abs2.(cells)))
sum_and_squares(x) = sum(x) + 0.5 * sum(abs2.(x))
@kernel normal_for_all_in_helpers(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum_of_named(y, q[1], q[2]) + sum_of_two_names(y, q[1], q[2]) + sum_and_squares(normal(q[1], 2q[2]).logpdf.(y))
end
@kernel normal_for_all_in_a_helper(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum_of_named(y, q[1], q[2])
end
@kernel normal_for_all_named(q::V, X::Matrix{Float64}, y::V) = begin
    cells = normal(q[1], q[2]).logpdf.(y)
    lp = sum(cells) + 0.5 * sum(abs2.(cells))
end
@kernel normal_for_all_twice(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(normal(q[1], q[2]).logpdf.(y)) + sum(sin.(y) .* normal(q[1], q[2]).logpdf.(y))
end
@kernel normal_for_a_matrix(q::V, X::Matrix{Float64}, y::V) = begin
    lp = law_of_all(X, q[1], q[2])
end
# Here something else still reads the entries of the sum, or a step of them, and does not
# do so by the name that the sum reads.
of_a_row(y, m) = ifelse(m > 0, y - m, y + m)
total_of(y, m) = sum(ifelse.(m > 0, y .- m, y .+ m))
half_squares(u, v) = 0.5 * sum(abs2.(u)) + v
written_out(y, m, s) = (x = of_a_row.(y, m); sum(ifelse.(m > 0, y .- m, y .+ m)) + s * sum(abs2.(x)))
named_again(y, m, s) = (x = of_a_row.(y, m); cells = ifelse.(m > 0, y .- m, y .+ m); sum(cells) + s * sum(abs2.(x)))
in_another(y, m, s) = (x = of_a_row.(y, m); s * total_of(y, m) + sum(abs2.(x)))
beside_it(y, m, s) = (x = of_a_row.(y, m); s * half_squares(x, total_of(y, m)))
step_of_it(y, m, s) = (cells = of_a_row.(y, m); s * half_squares(y .- m, sum(cells)))
for name in (:written_out, :named_again, :in_another, :beside_it, :step_of_it)
    @eval @kernel $(Symbol(:sum_, name))(q::V, X::Matrix{Float64}, y::V) = begin
        lp = $name(y, q[1], q[2])
    end
end
of_a_total(y, m, s) = (cells = normal(m, s).logpdf.(y); total = sum(cells); half = 0.5; half * total)
chained(y, m, s) = (a = cells = normal(m, s).logpdf.(y); sum(cells) + 0.5 * sum(abs2.(a)))
of_a_block(y, m, s) = (t = begin cells = normal(m, s).logpdf.(y) end; sum(cells) + 0.5 * sum(abs2.(t)))
@kernel sum_chained_in_a_helper(q::V, X::Matrix{Float64}, y::V) = begin
    lp = chained(y, q[1], q[2])
end
@kernel sum_of_a_block(q::V, X::Matrix{Float64}, y::V) = begin
    lp = of_a_block(y, q[1], q[2])
end
@kernel sum_in_an_arm(q::V, X::Matrix{Float64}, y::V) = begin
    lp = q[1] > 1 ? sum(normal(q[1], q[2]).logpdf.(y)) : 0.5 * q[2]
end
@kernel named_sum_in_an_arm(q::V, X::Matrix{Float64}, y::V) = begin
    lp = (if q[1] > 1
        cells = normal(q[1], q[2]).logpdf.(y)
        sum(cells)
    else
        q[2]
    end) + q[1]
end
in_an_arm(y, m, s) = m > 1 ? (cells = normal(m, s).logpdf.(y); sum(cells)) : sum(normal(m, 2s).logpdf.(y))
@kernel sum_in_an_arm_of_a_helper(q::V, X::Matrix{Float64}, y::V) = begin
    lp = in_an_arm(y, q[1], q[2])
end
@kernel sum_in_an_arm_by_the_data(q::V, X::Matrix{Float64}, y::V) = begin
    lp = length(y) > 1 ? sum(normal(q[1], q[2]).logpdf.(y)) : q[1]
end
@kernel sum_of_a_total(q::V, X::Matrix{Float64}, y::V) = begin
    lp = of_a_total(y, q[1], q[2])
end
@kernel sum_chained(q::V, X::Matrix{Float64}, y::V) = begin
    lp = (a = cells = normal(q[1], q[2]).logpdf.(y); sum(cells) + 0.5 * sum(abs2.(a)))
end
@kernel sum_step_in_the_graph(q::V, X::Matrix{Float64}, y::V) = begin
    m = q[1]
    cells = of_a_row.(y, m)
    u = y .- m
    total = sum(cells)
    lp = q[2] * total - 0.5 * sum(abs2.(u))
end
# A constant that throws: only where there is a row.
@kernel scale_below_zero(q::V, X::Matrix{Float64}, y::V) = begin
    lp = sum(logged.(y, -1.0)) * q[1]
end
# In a loop only the side of a law's branch that is taken runs.
@kernel normal_in_a_loop(q::V, X::Matrix{Float64}, y::V) = begin
    mu = X * q
    lp = begin
        total = 0.0
        for i in eachindex(y)
            total += normal_score(y[i], mu[i], q[1])
        end
        total
    end
end
@kernel counts_in_a_loop(q::V, X::Matrix{Float64}, y::V) = begin
    mu = X * q
    lp = begin
        total = 0.0
        for i in eachindex(y)
            total += poisson_score(i, mu[i]) * y[i]
        end
        total
    end
end
# A law on one side of a branch.
@kernel in_a_branch(q::V, y::Float64) = begin
    lp = y > 0 ? normal(q[1], q[2]).logpdf(y) : poisson(; log_rate = q[1]).logpdf(3)
end

const REAL = (0.5, 2.5)
const COUNTS = (0, 1, 3, 7)
const LAWS = (; special_functions = REAL, of_normal = REAL, of_normal_log_scale = REAL,
    of_poisson = COUNTS, of_poisson_log_rate = COUNTS, of_binomial = COUNTS, of_binomial_logit = COUNTS,
    of_bernoulli_logit = (true, false), of_gamma = REAL, of_beta = (0.25, 0.75), of_exponential = REAL,
    of_lognormal = REAL, of_student_t = REAL, of_cauchy = REAL, of_laplace = REAL, of_logistic = REAL,
    of_weibull = REAL, of_negative_binomial = COUNTS, of_inverse_gamma = REAL, of_beta_binomial = COUNTS,
    of_normal_logcdf = (0.5, 2.5, -20.0), of_normal_logccdf = (0.5, 2.5, 20.0), in_a_branch = (0.5, -0.5),
    keyword_law_in_a_helper = REAL, law_in_a_helper = REAL, count_law_in_a_helper = COUNTS, law_as_an_argument = REAL)

# A statement with the sum of the array before it, which cannot be taken apart and is called
# whole: the array has to be made for it all the same.
module SumsBeforeACall
using ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
import LogExpFunctions: log1pexp, logaddexp
const V = Vector{Float64}
bent(t, a) = a > 1 ? t * a : t + a
odd(t, a) = t > 0 ? t * a : (a > 100 ? throw(DomainError(a)) : a)
# The name that the array of `bent.(y, q[1])` gets in the gradient.
chosen_2 = [1000.0, 1000.0, 1000.0]
@kernel beside_a_global(q::V, y::V) = begin
    cells = bent.(y, q[1])
    more::Bool = begin
        a = sum(cells); b = a * q[1]; c = b * a; d = c + b
        any(t -> t > d, 100 .* y)
    end
    lp = more ? q[1]^2 : 3q[2]
end
@kernel of_a_law(q::V, y::V) = begin
    cells = normal(q[1], q[2]).logpdf.(y)
    more::Bool = begin
        a = sum(cells)
        any(t -> t > a, y)
    end
    lp = more ? q[1]^2 : 3q[2]
end
@kernel whole_number(q::V, y::V) = begin
    cells = bent.(y, q[1])
    many::Int = begin
        a = sum(cells)
        length([t for t in y if t > a])
    end
    lp = many > 0 ? q[1]^2 : 3q[2]
end
@kernel in_a_scan(q::V, y::V) = begin
    x = scan(y, Ref(q), Ref(y); init = 0.5) do s, yt, q, y
        cells = bent.(y, q[1])
        more::Bool = begin
            a = sum(cells)
            any(e -> e > a, y)
        end
        next = more ? s * q[1] + yt : s + q[2] * yt
        (next, next)
    end
    lp = sum(x)
end
# The first call of the statement is one that the slope of `log1pexp` has written already.
@kernel after_a_softplus(q::V, y::V) = begin
    t = q[1] - 2
    a = log1pexp(t)
    more::Bool = begin
        d = abs(t)
        any(e -> e > d, y)
    end
    b = abs(t) * q[2]
    lp = more ? a + b : a - 2b
end
@kernel after_a_sum_of_exps(q::V, y::V) = begin
    t = q[1] + 1.8
    u = q[2]
    a = logaddexp(t, u)
    more::Bool = begin
        d = t - u
        any(e -> e > d, y)
    end
    b = (t - u) * u
    lp = more ? a + b : a - 2b
end
# In the cell of a plate, at each place that takes steps back there.
@kernel shared_by_cells(q::V, y::V) = begin
    @plate for i in eachindex(y)
        cells = bent.(y, q[1])
        total = log(sum(cells))
        a[i] = total * y[i]
    end
    lp = sum(a) + q[2]
end
@kernel shared_beside_a_loop(q::V, y::V) = begin
    @plate for i in eachindex(y)
        cells = bent.(y, q[1])
        a[i] = sum(cells) * odd(y[i], q[2])
    end
    lp = sum(a)
end
@kernel shared_and_called(q::V, y::V) = begin
    @plate for i in eachindex(y)
        cells = bent.(y, q[1])
        more::Bool = begin
            t = sum(cells); u = t * q[1]; w = u + t
            any(e -> e > w, y)
        end
        a[i] = more ? q[1] * y[i] : q[2]
    end
    lp = sum(a)
end
end
