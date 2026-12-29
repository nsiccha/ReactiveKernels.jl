module BetaEndsExportedTests
# The Beta density at and next to the ends of its interval, in both ways the
# law is written, through C++, JavaScript and JAX: each gives Julia's values,
# which test_positive_families.jl compares with Distributions.
using Test, Libdl, ReactiveKernels
using ReactiveKernels: jax_source, js_run, js_source
using ReactiveKernelsCpp
import ReactiveKernelsJS
using ReactiveKernelsDistributionKernels.DistributionKernelSources: beta
import SpecialFunctions
include("../../ReactiveKernels/test/cpp_test_helpers.jl")
include("beta_end_slopes.jl")
isdefined(@__MODULE__, :rk_jax_evaluate) ||
    include("../../ReactiveKernelsJAX/test/jax_python.jl")

@kernel beta_shapes(x::Float64, a::Float64, b::Float64) = begin
    result = beta(a, b).logpdf(x)
end
@kernel beta_at(p::Vector{Float64}) = begin
    result = beta(p[2], p[3]).logpdf(p[1])
end
@kernel beta_at_log_odds(p::Vector{Float64}) = begin
    result = beta(; logit_mu = p[2], precision = p[3]).logpdf(p[1])
end
@kernel beta_log_odds(x::Float64, t::Float64, precision::Float64) = begin
    result = beta(; logit_mu = t, precision).logpdf(x)
end
@kernel beta_shapes_rows(x::Vector{Float64}, a::Vector{Float64}, b::Vector{Float64}) = begin
    result = plate(x, a, b) do xi, ai, bi; beta(ai, bi).logpdf(xi); end
end
@kernel beta_log_odds_rows(x::Vector{Float64}, t::Vector{Float64}, precision::Vector{Float64}) = begin
    result = plate(x, t, precision) do xi, ti, pi; beta(; logit_mu = ti, precision = pi).logpdf(xi); end
end

@kernel between(x::Vector{Float64}, low::Vector{Float64}, high::Vector{Float64}) = begin
    result = plate(x, low, high) do xi, li, hi; ifelse(li < xi, ifelse(xi < hi, 1.0, 0.0), 0.0); end
end

const X = (0.0, 1.0, nextfloat(0.0), floatmin(Float64), prevfloat(1.0), 0.25, -nextfloat(0.0), nextfloat(1.0), -0.1, 1.1)
# Log odds of zero give two exact shapes. At ±1000 one rounds to zero and the other to the precision, and Inf and NaN leave no density.
const LAWS = (
    (:beta_shapes, beta_shapes, beta_shapes_rows, [[(x, a, b) for a in (0.5, 1.0, 2.0) for b in (0.5, 1.0, 2.0) for x in X]; [(x, 2.0, 3.0) for x in X]; BETA_LARGE_POINTS]),
    (:beta_log_odds, beta_log_odds, beta_log_odds_rows,
        [[(x, 0.0, precision) for precision in (1.0, 2.0, 4.0) for x in X]; [(x, 0.0, precision) for precision in (5.11e305, 2.0e306, 1.0e308) for x in (0.0, 1.0)];
         [(x, t, precision) for t in (Inf, -Inf, NaN, 1000.0, -1000.0) for precision in (1.0, 2.0) for x in (0.0, 0.25, 1.0)]]),
)
agree(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-12)

@testset "the exported density has all three kinds of end" begin
    for (_, law, _, points) in LAWS
        native = prepare(law; want = :result)
        values = [native(point...) for point in points if point[1] in (0.0, 1.0)]
        @test any(isfinite, values) && any(==(Inf), values) && any(==(-Inf), values)
    end
end

@testset "beta density at its ends through C++" begin
    flags, boost = cpp_boost("boost/math/special_functions/digamma.hpp")
    if !boost
        @test_skip cpp_boost_skip("boost/math/special_functions/digamma.hpp")
    else
        for runtime in (:exceptions, :portable)
            portable = runtime === :portable
            sources = [cpp_source(law; want = :result, name, runtime) for (name, law, _, _) in LAWS]
            handle = Libdl.dlopen(cpp_library(join(sources, "\n"); exceptions = !portable, flags))
            try
                @testset "$name $runtime" for (name, law, _, points) in LAWS
                    entry, native, out = Libdl.dlsym(handle, name), prepare(law; want = :result), Ref(NaN)
                    for point in points
                        actual = if portable
                            @test ccall(entry, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}), point[1], point[2], point[3], out) == 0
                            out[]
                        else
                            ccall(entry, Cdouble, (Cdouble, Cdouble, Cdouble), point[1], point[2], point[3])
                        end
                        @test agree(actual, native(point...))
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "beta density at its ends through JavaScript" begin
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "Node is needed"
    else
        @testset "$name" for (name, law, _, points) in LAWS
            native = prepare(law; want = :result)
            source = js_source(law; want = :result, name = :law)
            for (point, answer) in zip(points, js_run(source, :law, points))
                @test answer.error === nothing && agree(answer.value, native(point...))
            end
        end
    end
end

@testset "beta density at its ends through JAX" begin
    @testset "$name" for (name, _, rows, all_points) in LAWS
        # XLA reads a subnormal number as zero.
        points = filter(point -> !issubnormal(point[1]), all_points)
        source = jax_source(rows; want = :result)
        if rk_jax_available()
            columns = ntuple(i -> [point[i] for point in points], 3)
            actual, expected = rk_jax_evaluate(source, :kernel, columns).value, prepare(rows; want = :result)(columns...)
            @test length(actual) == length(expected) == length(points) && all(agree.(actual, expected))
        else
            @test_skip "JAX is needed (RK_JAX_PYTHON)"
        end
    end
end

@testset "beta density at a subnormal x through JAX" begin
    # JAX 0.12.2.dev20261226 on a CPU takes such an `x` for 0 in the comparisons of the
    # law, on either side of it, and gives the density of the end. The right one is another: for
    # (2, 3) it is finite above 0, and below 0 it is `-Inf` for all shapes. A small
    # program asks JAX whether each `x` lies strictly on its side of 0.
    if rk_jax_available()
        shapes = ((0.5, 2.0), (1.0, 2.0), (2.0, 3.0), (1.0e293, floatmax(Float64)), (floatmax(Float64), 1.0e293), (1.0e306, 1.0e306))
        points = [(x, a, b) for (a, b) in shapes for x in (nextfloat(0.0), 1.0e-310, prevfloat(0.0), -1.0e-310)]
        columns = ntuple(i -> [point[i] for point in points], 3)
        actual = rk_jax_evaluate(jax_source(beta_shapes_rows; want = :result), :kernel, columns).value
        sides = (columns[1], [x > 0 ? 0.0 : -1.0 for x in columns[1]], [x > 0 ? 1.0 : 0.0 for x in columns[1]])
        told_apart = rk_jax_evaluate(jax_source(between; want = :result), :kernel, sides).value
        native = prepare(beta_shapes; want = :result)
        @test length(actual) == length(told_apart) == length(points)
        @test all(in((0.0, 1.0)), told_apart)
        @test prepare(between; want = :result)(sides...) == ones(length(points))
        @testset "at $point" for (value, apart, point) in zip(actual, told_apart, points)
            @test agree(value, apart == 1 ? native(point...) : native(0.0, point[2], point[3]))
        end
        @test isfinite(native(1.0e-310, 2.0, 3.0))
        @test all(point -> point[1] > 0 || native(point...) == -Inf, points)
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end

@testset "beta slopes at its ends through JAX's own derivative" begin
    if rk_jax_available()
        by_jax(law, points) = [Tuple(answer.grad) for answer in rk_jax_evaluate_cases([(; src = jax_source(law; want = :result),
            args = (collect(point),), grad = true, prepare = false) for point in points])]
        points = [BETA_END_POINTS; BETA_LARGE_POINTS]
        test_beta_slopes(by_jax(beta_at, points), points, beta_end_slopes)
        @testset "by the log odds" begin
            test_beta_slopes(by_jax(beta_at_log_odds, BETA_ODDS_END_POINTS), BETA_ODDS_END_POINTS, beta_odds_end_slopes, BETA_ODDS_KNOWN)
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end
end
