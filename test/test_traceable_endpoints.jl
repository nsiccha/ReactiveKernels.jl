module TraceableEndpointTests
using ReactiveKernels, ReactiveKernelsCpp, DifferentiationInterface, Enzyme, Libdl, Test
import ReactiveKernelsJS
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    lognormal, normal, standard_normal
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

# A `@traceable` method calls a kernel-object endpoint as an `@kernel` body
# does: `lognormal(a, b).logpdf(x)` is the endpoint's math, evaluated where it
# is written. The method used to run Julia's own `lognormal(a, b)`, which
# binds kernel-valued ports and rejects numbers (`kernel object :lognormal has
# 0 unbound kernel port(s), but received 2`), and the source readers met an
# object call they had no translation for (snag `traceable-law-en-a583333b`).

# An object whose endpoint calls a sibling inside a lazy arm, and a kernel.
@kernel shifted(location::Float64, scale::Float64) = begin
    standardized(x::Float64)::Float64 = (x - location) / scale
    squared(x::Float64)::Float64 = begin
        z::Float64 = scale == 0 ? 0.0 : standardized(x)
        z * z
    end
end
@kernel square(v::Float64) = begin
    y = v * v
end

const LOCATION = 0.1

@traceable reported(x, a, b) = lognormal(a, b).logpdf(x)
@traceable computed(x, a, b) = normal(a + 0.25, exp(b)).logpdf(log(x))
@traceable ownerless(z, a, b) = standard_normal.logpdf(z) * a + b
@traceable function guarded(x, a, b)
    x <= 0 && return -Inf
    density = lognormal(a, b).logpdf(x)
    density
end
@traceable own_object(x, a, b) = shifted(a, b).squared(x)
@traceable called_kernel(x, a, b) = square(x) * a + b
@traceable interval(x, a, b) = lognormal(a, b).cdf(x + 1) - lognormal(a, b).cdf(x)
@traceable from_global(x, b) = lognormal(LOCATION, b).logpdf(x)
@traceable function looped(x, m, s)
    total = 0.0
    for i in eachindex(m)
        total += normal(m[i], s).logpdf(x)
    end
    total
end
@traceable folded(x, m, s) = sum(normal(m[i], s).logpdf(x) for i in eachindex(m); init = 0.0)
# A formal, and a closure parameter, named as the law: the call is theirs.
@traceable formal_named_as_law(normal, x) = normal(x)
@traceable parameter_named_as_kernel(x) = (square -> square(x))(sin)

@kernel reported_helper(x::Float64, a::Float64, b::Float64) = begin
    value = reported(x, a, b)
end
@kernel reported_direct(x::Float64, a::Float64, b::Float64) = begin
    value = lognormal(a, b).logpdf(x)
end
@kernel computed_helper(x::Float64, a::Float64, b::Float64) = begin
    value = computed(x, a, b)
end
@kernel computed_direct(x::Float64, a::Float64, b::Float64) = begin
    value = normal(a + 0.25, exp(b)).logpdf(log(x))
end
@kernel ownerless_helper(x::Float64, a::Float64, b::Float64) = begin
    value = ownerless(x, a, b)
end
@kernel ownerless_direct(x::Float64, a::Float64, b::Float64) = begin
    value = standard_normal.logpdf(x) * a + b
end
@kernel guarded_helper(x::Float64, a::Float64, b::Float64) = begin
    value = guarded(x, a, b)
end
@kernel guarded_direct(x::Float64, a::Float64, b::Float64) = begin
    value = x <= 0 ? -Inf : lognormal(a, b).logpdf(x)
end
@kernel own_object_helper(x::Float64, a::Float64, b::Float64) = begin
    value = own_object(x, a, b)
end
@kernel own_object_direct(x::Float64, a::Float64, b::Float64) = begin
    value = shifted(a, b).squared(x)
end
@kernel called_kernel_helper(x::Float64, a::Float64, b::Float64) = begin
    value = called_kernel(x, a, b)
end
@kernel called_kernel_direct(x::Float64, a::Float64, b::Float64) = begin
    value = square(x) * a + b
end
@kernel interval_helper(x::Float64, a::Float64, b::Float64) = begin
    value = interval(x, a, b)
end
@kernel cdf_direct(x::Float64, a::Float64, b::Float64) = begin
    value = lognormal(a, b).cdf(x)
end
@kernel looped_helper(x::Float64, m::Vector{Float64}, s::Float64) = begin
    value = looped(x, m, s)
end

const POSITIVE = ((1.2, 0.1, 0.4), (0.3, -0.5, 1.7), (25.0, 2.0, 0.2))
const CASES = (
    (:reported, reported_helper, reported_direct, POSITIVE),
    (:computed, computed_helper, computed_direct, POSITIVE),
    (:ownerless, ownerless_helper, ownerless_direct, (POSITIVE..., (-0.8, 0.1, 0.4))),
    # x <= 0 returns before the endpoint, which the else arm of the direct
    # kernel does not evaluate either.
    (:guarded, guarded_helper, guarded_direct, (POSITIVE..., (-1.0, 0.1, 0.4), (0.0, 0.1, 0.4))),
    # A zero scale takes the endpoint's own guarded arm.
    (:own_object, own_object_helper, own_object_direct, (POSITIVE..., (1.2, 0.1, 0.0))),
    (:called_kernel, called_kernel_helper, called_kernel_direct, POSITIVE),
)

normal_logpdf(x, mu, sigma) = -0.5 * ((x - mu) / sigma)^2 - log(sigma) - 0.5 * log(2pi)
lognormal_logpdf(x, mu, sigma) = normal_logpdf(log(x), mu, sigma) - log(x)

@testset "a @traceable method calls endpoints and kernels as an @kernel body does" begin
    for (label, helper, direct, points) in CASES
        k = prepare(helper; want = :value)
        d = prepare(direct; want = :value)
        ignored = prepare(helper; want = :value, on_error = :ignore)
        @testset "$label" begin
            for p in points
                @test k(p...) === d(p...)
                @test ignored(p...) === d(p...)
            end
        end
    end
    # The reported helper, at the reported point.
    @test prepare(reported_helper; want = :value)(1.2, 0.1, 0.4) ≈
        lognormal_logpdf(1.2, 0.1, 0.4) rtol = 1e-14
    # The method itself is an ordinary, concretely inferred Julia method.
    @test @inferred(reported(1.2, 0.1, 0.4)) ===
        prepare(reported_direct; want = :value)(1.2, 0.1, 0.4)
    @test from_global(1.2, 0.4) === reported(1.2, LOCATION, 0.4)
    # Each endpoint call is that endpoint's value.
    cdf = prepare(cdf_direct; want = :value)
    for (x, a, b) in POSITIVE
        @test @inferred(interval(x, a, b)) === cdf(x + 1, a, b) - cdf(x, a, b)
        @test prepare(interval_helper; want = :value)(x, a, b) === interval(x, a, b)
    end
    # Inside a loop or a generator the endpoint reads the names the scope binds.
    m = [0.1, -0.3, 2.0]
    expected = sum(normal_logpdf(1.3, mu, 0.7) for mu in m)
    @test looped(1.3, m, 0.7) ≈ expected rtol = 1e-14
    @test folded(1.3, m, 0.7) ≈ expected rtol = 1e-14
    @test prepare(looped_helper; want = :value)(1.3, m, 0.7) === looped(1.3, m, 0.7)
    @test looped(1.3, Float64[], 0.7) === 0.0
    @test m == [0.1, -0.3, 2.0]
    # A name the method binds is that value, not the module's law or kernel.
    @test formal_named_as_law(sin, 0.5) === sin(0.5)
    @test parameter_named_as_kernel(0.5) === sin(0.5)
end

@testset "a @traceable endpoint call is checked where the method is defined" begin
    @test_throws "expects 2 owner argument(s), got 1" macroexpand(@__MODULE__,
        :(@traceable one_owner(x, a) = lognormal(a).logpdf(x)))
    @test_throws "expects 1 argument(s), got 2" macroexpand(@__MODULE__,
        :(@traceable two_arguments(x, a, b) = lognormal(a, b).logpdf(x, 1.0)))
end

@testset "native reverse through a @traceable endpoint call" begin
    reverse = AutoEnzyme(; mode = Enzyme.Reverse)
    for (label, helper, direct, points) in CASES
        p = first(points)
        gradient(spec) = (k = prepare(spec; want = :value);
            ad_gradient(prepare_ad(k, reverse, p...; active = (:x, :a, :b)), p...))
        @testset "$label" begin
            @test collect(gradient(helper)) ≈ collect(gradient(direct)) rtol = 1e-12
        end
    end
    x, a, b = first(POSITIVE)
    z = (log(x) - a) / b
    k = prepare(reported_helper; want = :value)
    @test collect(ad_gradient(prepare_ad(k, reverse, x, a, b; active = (:x, :a, :b)), x, a, b)) ≈
        [-(1 + z / b) / x, z / b, (z^2 - 1) / b] rtol = 1e-12
    m = [0.1, -0.3, 2.0]
    k = prepare(looped_helper; want = :value)
    @test ad_gradient(prepare_ad(k, reverse, 1.3, m, 0.7; active = :m), 1.3, m, 0.7) ≈
        (1.3 .- m) ./ 0.7^2 rtol = 1e-12
end

@testset "C++ source of a @traceable endpoint call" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        native = Dict(label => prepare(direct; want = :value) for (label, _, direct, _) in CASES)
        for runtime in (:exceptions, :portable)
            source = join(cpp_source(helper; want = :value, name = label, runtime)
                          for (label, helper, _, _) in CASES)
            mktempdir() do dir
                file = joinpath(dir, "helpers.cpp")
                library = joinpath(dir, "helpers." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    out = Ref(-7.0)
                    for (label, _, _, points) in CASES
                        fn = Libdl.dlsym(handle, label)
                        for (x, a, b) in points
                            value = if runtime === :portable
                                @test ccall(fn, Cint, (Cdouble, Cdouble, Cdouble, Ref{Cdouble}),
                                            x, a, b, out) == 0
                                out[]
                            else
                                ccall(fn, Cdouble, (Cdouble, Cdouble, Cdouble), x, a, b)
                            end
                            # The C library and Julia round `log` independently.
                            @test isequal(value, native[label](x, a, b)) ||
                                isapprox(value, native[label](x, a, b); rtol = 1e-14)
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "JAX and JavaScript sources of a @traceable endpoint call" begin
    have = (:x, :a, :b)
    types = (; x = Float64, a = Float64, b = Float64)
    node = ReactiveKernelsJS.default_node() !== nothing
    for (label, helper, direct, points) in CASES
        native = prepare(direct; want = :value)
        @testset "$label" begin
            src = jax_source(helper; have, want = :value, types)
            @test occursin("def kernel(", src.text)
            if rk_jax_available()
                results = rk_jax_evaluate_cases([(; src, args = p, grad = false, prepare = false) for p in points])
                for (p, result) in zip(points, results)
                    @test haskey(result, :value) && (isequal(result.value, native(p...)) ||
                        isapprox(result.value, native(p...); rtol = 1e-12))
                end
            end
            source = ReactiveKernels.js_source(helper; have, want = :value, types)
            if node
                for (p, o) in zip(points, ReactiveKernels.js_run(source, :kernel, collect(points)))
                    @test o.error === nothing
                    @test isequal(o.value, native(p...)) ||
                        isapprox(o.value, native(p...); rtol = 1e-12)
                end
            end
        end
    end
end
end
