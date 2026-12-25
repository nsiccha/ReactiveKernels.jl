module CppLinkScaleLawTests

using Test, Libdl, ReactiveKernels, ReactiveKernelsCpp
using ReactiveKernelsDistributionKernels: DistributionKernelSources
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    bernoulli, beta, beta_binomial, binomial, gamma, gumbel, negative_binomial
import SpecialFunctions

# Densities that select a formula by a limit of `Float64` (the smallest
# normal number, half the unit roundoff). `cpp_source` refuses a number it
# reads from a global, because it cannot tell a limit from a model's setting,
# so the laws state each limit as a recorded function.
@kernel bernoulli_cloglog(y::Bool, t::Float64) = begin
    result = bernoulli(; cloglog = t).logpdf(y)
end
@kernel binomial_cloglog(y::Int64, n::Int64, t::Float64) = begin
    result = binomial(; n, cloglog = t).logpdf(y)
end
@kernel gumbel_logccdf(x::Float64, t::Float64) = begin
    result = gumbel(t, 1.0).logccdf(x)
end
@kernel gamma_log_rate(x::Float64, shape::Float64, t::Float64) = begin
    result = gamma(; shape, log_rate = t).logpdf(x)
end
@kernel beta_logit_mean(x::Float64, precision::Float64, t::Float64) = begin
    result = beta(; logit_mu = t, precision).logpdf(x)
end
@kernel beta_binomial_logit_mean(y::Int64, n::Int64, precision::Float64, t::Float64) = begin
    result = beta_binomial(; n, logit_mu = t, precision).logpdf(y)
end
@kernel negative_binomial_log_shape(y::Int64, p::Float64, t::Float64) = begin
    result = negative_binomial(; log_r = t, p).logpdf(y)
end
# One predictor per row, as a regression has.
@kernel cloglog_rows(y::Vector{Int64}, eta::Vector{Float64}, t::Float64) = begin
    terms = plate(y, eta) do yi, ei
        bernoulli(; cloglog = ei + t).logpdf(yi == 1)
    end
    result = sum(terms)
end

around(limit) = (prevfloat(limit), limit, nextfloat(limit))
const HALF_ROUNDOFF = log(eps(Float64) / 2)
const LOG_MAX = log(floatmax(Float64))
const DIRECT_RATE = log(eps(floatmax(Float64)) / 2)
const LARGE_SHAPE = LOG_MAX - log(LOG_MAX)
const PREDICTORS = (-800.0, -40.0, around(HALF_ROUNDOFF)..., -5.0, around(log(log(2.0)))..., 0.0, 3.7, 9.0, 40.0)

# Each kernel with points on both sides of its limits. The last argument is
# the parameter on the link scale; the derivative is taken in it.
const LAWS = (
    (:bernoulli_cloglog, bernoulli_cloglog,
        [(y, t) for y in (false, true) for t in (PREDICTORS..., around(LOG_MAX)..., 800.0)]),
    (:binomial_cloglog, binomial_cloglog,
        [(y, n, t) for (y, n) in ((0, 0), (0, 3), (2, 5), (4, 4)) for t in PREDICTORS]),
    (:gumbel_logccdf, gumbel_logccdf, [(x, 0.5) for x in (-3.0, 0.5, 2.0, 30.0, 37.0, 38.0, 400.0)]),
    (:gamma_log_rate, gamma_log_rate,
        [(x, shape, t) for shape in (0.7, 1.0, 4.5)
            for (x, t) in ((0.3, -2.0), (2.0, 1.5), ((exp(-t), t) for t in around(DIRECT_RATE))...,
                           (1e-300, 700.0), (1e300, -700.0))]),
    (:beta_logit_mean, beta_logit_mean,
        [(x, precision, t) for x in (0.2, 0.9)
            for (precision, t) in ((3.0, 0.4), (50.0, -3.0), (2.0, 720.0), (2.0, -720.0), (1e-307, -5.0))]),
    (:beta_binomial_logit_mean, beta_binomial_logit_mean,
        [(y, n, precision, t) for (y, n) in ((0, 4), (3, 7), (5, 5))
            for (precision, t) in ((3.0, 0.4), (50.0, -3.0), (2.0, 720.0), (2.0, -720.0), (1e-307, -5.0))]),
    (:negative_binomial_log_shape, negative_binomial_log_shape,
        [(y, p, t) for y in (0, 3, 70) for (p, t) in ((0.3, 0.5), (0.9, 3.0), (0.4, -720.0),
            ((prevfloat(1.0), t) for t in (30.0, around(LARGE_SHAPE)...))...)]),
)

# The BetaBinomial mass of a count that is certain in the limit is a sum of log
# beta functions whose exact value is 0; both languages return its rounding
# error. The other densities keep their relative accuracy next to 0.
rounding(name) = name === :beta_binomial_logit_mean ? 1e-14 : 0.0

@generated function call_scalar(entry, portable::Bool, arguments::T) where {T<:Tuple}
    types = fieldtypes(T)
    values = [:(arguments[$i]) for i in eachindex(types)]
    quote
        portable || return ccall(entry, Cdouble, ($(types...),), $(values...))
        out = Ref(NaN)
        status = ccall(entry, Cint, ($(types...), Ref{Cdouble}), $(values...), out)
        status == 0 ? out[] : error("status $status")
    end
end
@generated function call_gradient(entry, arguments::T) where {T<:Tuple}
    types = fieldtypes(T)
    values = [:(arguments[$i]) for i in eachindex(types)]
    quote
        value, slope = Ref(NaN), Ref(NaN)
        status = ccall(entry, Cint, ($(types...), Ref{Cdouble}, Ref{Cdouble}), $(values...), value, slope)
        status == 0 ? (value[], slope[]) : error("status $status")
    end
end

@testset "link-scale densities through C++" begin
    compiler = Sys.which("c++")
    boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
    includes = isempty(boost) ? String[] : ["-isystem", boost]
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        rows = prepare(cloglog_rows; want = :result)
        for runtime in (:exceptions, :portable)
            portable = runtime === :portable
            sources = [cpp_source(law; want = :result, name, runtime) for (name, law, _) in LAWS]
            push!(sources, cpp_source(cloglog_rows; want = :result, name = :cloglog_rows, runtime))
            @test occursin("for (", last(sources))
            mktempdir() do dir
                file = joinpath(dir, "laws.cpp"); library = joinpath(dir, "laws." * Libdl.dlext)
                write(file, join(sources, "\n"))
                flags = portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $includes $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    @testset "$name $runtime" for (name, law, points) in LAWS
                        entry, native = Libdl.dlsym(handle, name), prepare(law; want = :result)
                        for point in points
                            actual, expected = call_scalar(entry, portable, point), native(point...)
                            @test isequal(actual, expected) || isapprox(actual, expected; rtol = 1e-12, atol = rounding(name))
                        end
                    end
                    entry, out = Libdl.dlsym(handle, :cloglog_rows), Ref(NaN)
                    for n in (0, 1, 7)
                        y, eta = Int64[isodd(i) for i in 1:n], Float64[2i - 6 for i in 1:n]
                        actual = if portable
                            @test ccall(entry, Cint, (Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                                        y, n, eta, n, 0.3, out) == 0
                            out[]
                        else
                            ccall(entry, Cdouble, (Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Cdouble), y, n, eta, n, 0.3)
                        end
                        @test actual ≈ rows(y, eta, 0.3) rtol = 1e-13
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

# The derivative of each density in its last argument, at 256 bits.
const digamma = SpecialFunctions.digamma
cloglog_slope(t) = (r = exp(big(t)); r / expm1(r))
shapes(precision, t) = (m = inv(1 + exp(-big(t))); w = inv(1 + exp(big(t))); (precision * m, precision * w, precision * m * w))
reference(::Val{:bernoulli_cloglog}, y, t) = y ? cloglog_slope(t) : -exp(big(t))
reference(::Val{:binomial_cloglog}, y, n, t) = y * cloglog_slope(t) - (n - y) * exp(big(t))
reference(::Val{:gumbel_logccdf}, x, t) = cloglog_slope(big(t) - x)
reference(::Val{:gamma_log_rate}, x, shape, t) = shape - exp(big(t)) * x
function reference(::Val{:beta_logit_mean}, x, precision, t)
    a, b, slope = shapes(precision, t)
    slope * (log(big(x)) - log1p(-big(x)) - digamma(a) + digamma(b))
end
# digamma(a + m) - digamma(a) for a whole count m
increment(a, m) = sum(inv(a + j) for j in 0:(m - 1); init = big(0.0))
function reference(::Val{:beta_binomial_logit_mean}, y, n, precision, t)
    a, b, slope = shapes(precision, t)
    slope * (increment(a, y) - increment(b, n - y))
end
function reference(::Val{:negative_binomial_log_shape}, y, p, t)
    r = exp(big(t))
    r * (increment(r, y) + log(big(p)))
end
# Gamma's slope is the difference `shape - rate * x`, which can cancel.
slope_rounding(name) = name === :gamma_log_rate ? 1e-15 : 1e-300
# At exactly its limit the negative binomial takes the constant arm of
# `ifelse(log_r < limit, log_r, limit)`, whose slope is 0, natively too.
known_wrong_slope(name, point) = name === :negative_binomial_log_shape && last(point) == LARGE_SHAPE

@testset "link-scale slopes through static Enzyme" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
    includes = isempty(boost) ? String[] : ["-isystem", boost]
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        mktempdir() do dir
            source = joinpath(dir, "slopes.cpp")
            primal, reverse, library = source * ".ll", source * ".bc", source * "." * Libdl.dlext
            write(source, join((cpp_source(law; want = :result, name, gradient = :t, runtime = :portable)
                                for (name, law, _) in LAWS), "\n"))
            run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC $includes -S -emit-llvm $source -o $primal`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $primal -o $reverse`)
            run(`$clang -O2 -shared -fPIC $reverse -o $library`)
            handle = Libdl.dlopen(library)
            try
                @testset "$name" for (name, law, points) in LAWS
                    entry, native = Libdl.dlsym(handle, Symbol(name, :_gradient)), prepare(law; want = :result)
                    for point in points
                        value, slope = call_gradient(entry, point)
                        expected = setprecision(() -> Float64(reference(Val(name), point...)), BigFloat, 256)
                        @test isequal(value, native(point...)) ||
                            isapprox(value, native(point...); rtol = 1e-12, atol = rounding(name))
                        right = isequal(slope, expected) ||
                            isapprox(slope, expected; rtol = 1e-10, atol = slope_rounding(name))
                        if known_wrong_slope(name, point)
                            @test_broken right
                        else
                            @test right
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
