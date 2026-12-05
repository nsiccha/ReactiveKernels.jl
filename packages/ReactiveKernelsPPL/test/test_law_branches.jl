using ReactiveKernels, ReactiveKernelsPPL, Distributions, Random, Test, Libdl
using DifferentiationInterface, Enzyme

# A law chosen by a condition (snag `rkppl-portable-c-480e6ade`, decision
# `0iahc5y`): `x ~ c ? A : B` and `if`/`elseif`/`else` choose between laws that
# share a support. The transform comes from that support, and the density is a
# lazy branch that scores only the selected law.

const LAW_TERNARY = @rkppl begin
    x ~ fam == 1 ? LogNormal(a, b) : restricted(Normal(a, b), 0, Inf)
    y .~ Normal.(x, 1.0)
end

const LAW_CHAIN = @rkppl begin
    x ~ if fam == 0
        LogNormal(a, b)
    elseif fam == 1
        Gamma(a, b)
    else
        truncated(Normal(a, b), 0, Inf)
    end
    y .~ Normal.(x, 1.0)
end

# A wrapper around the whole conditional bounds every law it chooses between.
const LAW_WRAPPED = @rkppl begin
    x ~ truncated(heavy ? Cauchy(a, b) : Normal(a, b), lo, hi)
    y .~ Normal.(x, 1.0)
end

const LAW_DATA_BOUNDS = @rkppl begin
    x ~ fam == 1 ? restricted(LogNormal(a, b), lo, hi) :
        restricted(Normal(a, b), max(0, lo), hi)
    y .~ Normal.(x, 1.0)
end

const LAW_Y = [1.2, 0.7, 1.9]

@testset "a law chosen by a condition: density and transform" begin
    a, b = 0.5, 0.8
    for fam in (0, 1)
        bound = LAW_TERNARY(; fam, a, b) | (; y = LAW_Y)
        built = build_kernel(bound)
        @test coordinate_names(built.layout) == [:x]
        for u in (-0.4, 0.3)
            x = exp(u)
            prior = fam == 1 ? logpdf(LogNormal(a, b), x) : logpdf(Normal(a, b), x)
            @test prepare_query(built, bound, :prior)([u]) ≈ prior rtol = 1e-13
            @test prepare_query(built, bound, :log_jacobian)([u]) ≈ u rtol = 1e-13
            @test prepare_query(built, bound, :sampler)([u]) ≈
                prior + u + sum(logpdf.(Normal.(x, 1.0), LAW_Y)) rtol = 1e-13
        end
    end
    for fam in (0, 1, 2)
        bound = LAW_CHAIN(; fam, a = 1.5, b = 0.8) | (; y = LAW_Y)
        built = build_kernel(bound)
        law = (LogNormal(1.5, 0.8), Gamma(1.5, 0.8), truncated(Normal(1.5, 0.8), 0, Inf))[fam + 1]
        u = 0.2
        @test prepare_query(built, bound, :prior)([u]) ≈ logpdf(law, exp(u)) rtol = 1e-12
    end
    for heavy in (false, true)
        bound = LAW_WRAPPED(; heavy, a = 0.5, b = 0.8, lo = -1.0, hi = 2.0) | (; y = LAW_Y)
        built = build_kernel(bound)
        u = 0.3
        s = 1 / (1 + exp(-u))
        x = -1.0 + 3.0 * s
        law = truncated(heavy ? Cauchy(0.5, 0.8) : Normal(0.5, 0.8), -1.0, 2.0)
        @test prepare_query(built, bound, :prior)([u]) ≈ logpdf(law, x) rtol = 1e-12
        @test prepare_query(built, bound, :log_jacobian)([u]) ≈ log(3.0) + log(s) + log(1 - s) rtol = 1e-12
    end
    # Supports that agree through the definitions they read: the bound
    # `max(0, lo)` is the lower bound `restricted(LogNormal(…), lo, hi)` has.
    for fam in (0, 1)
        bound = LAW_DATA_BOUNDS(; fam, a = 0.5, b = 0.8, lo = 0.25, hi = 3.0) | (; y = LAW_Y)
        built = build_kernel(bound)
        u = -0.1
        s = 1 / (1 + exp(-u))
        x = 0.25 + 2.75 * s
        prior = fam == 1 ? logpdf(LogNormal(0.5, 0.8), x) : logpdf(Normal(0.5, 0.8), x)
        @test prepare_query(built, bound, :prior)([u]) ≈ prior rtol = 1e-12
    end
end

# Only the selected law is differentiated: native Enzyme's gradient of the
# sampler density is the selected law's, in closed form for the ternary and
# against central differences for the chain.
@testset "a law chosen by a condition: native Enzyme gradient" begin
    gradient(bound, u) = begin
        built = build_kernel(bound)
        sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        g = similar(u)
        value, _ = sampler_value_and_gradient!(sampler, g, u)
        (; value, g, f = prepare_query(built, bound, :sampler))
    end
    a, b = 0.5, 0.8
    for fam in (0, 1)
        u = [0.3]
        r = gradient(LAW_TERNARY(; fam, a, b) | (; y = LAW_Y), u)
        x = exp(u[1])
        prior = fam == 1 ? -1 - (u[1] - a) / b^2 : -(x - a) / b^2 * x
        @test r.value ≈ r.f(u) rtol = 1e-13
        @test r.g[1] ≈ prior + 1 + sum((LAW_Y .- x) .* x) rtol = 1e-12
    end
    h = cbrt(eps(Float64))
    for fam in (0, 1, 2)
        u = [0.2]
        r = gradient(LAW_CHAIN(; fam, a = 1.5, b = 0.8) | (; y = LAW_Y), u)
        @test r.g[1] ≈ (r.f(u .+ h) - r.f(u .- h)) / 2h rtol = 1e-7
    end
end

@testset "a law chosen by a condition: draws" begin
    draws(model, fam) = [prepare_prior(model(; fam, a = 0.5, b = 0.8) | (; y = LAW_Y))(Xoshiro(seed)).x
        for seed in 1:20]
    plain = @rkppl begin
        x ~ LogNormal(a, b)
        y .~ Normal.(x, 1.0)
    end
    @test draws(LAW_CHAIN, 0) == [prepare_prior(plain(; a = 0.5, b = 0.8) | (; y = LAW_Y))(Xoshiro(seed)).x
        for seed in 1:20]
    @test all(>(0), draws(LAW_CHAIN, 2))
end

@testset "a law chosen by a condition: refusals" begin
    lower(ex, data) = ReactiveKernelsPPL.lower_rkppl(ex, data; conditioned = (:y,))
    data = (; fam = 1, a = 0.5, b = 0.8, y = LAW_Y)
    # Laws that differ in support are refused, naming both.
    e = try
        lower(:(begin
            x ~ fam == 1 ? LogNormal(a, b) : Normal(a, b)
            y .~ Normal.(x, 1.0)
        end), data)
        nothing
    catch err
        err
    end
    @test e isa ContractValidationError
    @test occursin("differ in support", sprint(showerror, e))
    @test occursin("lognormal", sprint(showerror, e)) && occursin("normal(a, b)", sprint(showerror, e))
    # A bound the family clips is not the unclipped bound: they differ when
    # `lo` is negative.
    @test_throws ContractValidationError lower(:(begin
        x ~ restricted(fam == 1 ? LogNormal(a, b) : Normal(a, b), lo, Inf)
        y .~ Normal.(x, 1.0)
    end), merge(data, (; lo = 0.5)))
    @test_throws SurfaceLoweringError lower(:(begin
        x ~ fam == 1 ? Poisson(a) : Normal(a, b)
        y .~ Normal.(x, 1.0)
    end), data)
    @test_throws SurfaceLoweringError lower(:(begin
        x ~ 1 ? LogNormal(a, b) : Gamma(a, b)
        y .~ Normal.(x, 1.0)
    end), data)
    @test_throws SurfaceLoweringError lower(:(begin
        x ~ if fam == 1
            LogNormal(a, b)
        end
        y .~ Normal.(x, 1.0)
    end), data)
end

@testset "a law chosen by a condition: JAX and C++" begin
    bound = LAW_TERNARY(; fam = 1, a = 0.5, b = 0.8) | (; y = LAW_Y)
    built = build_kernel(bound)
    # The condition reads data alone, so JAX prepares it once per data set
    # and the density branches on that static value.
    @test occursin("if x_condition:", jax_source(built, bound).text)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        unit = join((ReactiveKernels.cpp_source(built, bound; name = :law_lp),
                     ReactiveKernels.cpp_source(built, bound; want = :data, name = :law_data)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "law.cpp"), joinpath(dir, "law." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp, data = Libdl.dlsym(handle, :law_lp), Libdl.dlsym(handle, :law_data)
                # One library scores either law: the data entry computes the
                # condition from `fam`.
                for fam in (0, 1)
                    b = LAW_TERNARY(; fam, a = 0.5, b = 0.8) | (; y = LAW_Y)
                    condition = Ref(false)
                    @test ccall(data, Cint, (Cdouble, Cdouble, Int64, Ptr{Cdouble}, Int64, Ref{Bool}),
                        0.5, 0.8, fam, LAW_Y, length(LAW_Y), condition) == 0
                    @test condition[] == (fam == 1)
                    value = Ref(NaN)
                    u = [0.3]
                    @test ccall(lp, Cint, (Ptr{Cdouble}, Int64, Cdouble, Cdouble, Int64, Ptr{Cdouble},
                        Int64, Bool, Ref{Cdouble}), u, 1, 0.5, 0.8, fam, LAW_Y, length(LAW_Y),
                        condition[], value) == 0
                    @test value[] ≈ prepare_query(build_kernel(b), b, :sampler)(u) rtol = 1e-13
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
