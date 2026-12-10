module LogBesselixTests
# `rk_logbesselix(nu, x) = log(besselix(nu, x))` in log space (snag
# hsgp-periodic-sq-692127c8): finite, with a finite derivative in x, where
# `besselix` underflows to 0, as a periodic Hilbert-space GP basis's weights
# do at a high harmonic `nu` and a long length scale (`x = 1 / rho^2`).
# Native Julia, `jax_source` and `cpp_source` run the one recorded algorithm
# and differentiate it by their own ordinary reverse pass.
#
# The C++ gradient checks run only when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21
# Enzyme plugin (`test_cpp_gradient_entry.jl`), with `RK_CPP_BOOST_INCLUDE`
# naming Boost's headers if the compiler does not find them; the JAX ones
# only with `RK_JAX_PYTHON` (`jax_python.jl`).

using ReactiveKernels, Test, Libdl
import SpecialFunctions, Enzyme

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

# log(besselix(nu, x)) and its x-derivative `nu/x + I_(nu+1)(x)/I_nu(x) - 1`,
# independently, by the power series in 512-bit arithmetic (DLMF 10.25.2).
function oracle(nu, x)
    setprecision(BigFloat, 512) do
        X = big(x)
        q = X^2 / 4
        series(order) = let term = big(1.0), total = big(1.0), m = 0
            while m < 3 || term > total * big(2.0)^-500
                m += 1
                term *= q / (m * (order + m))
                total += term
            end
            total
        end
        s0, s1 = series(nu), series(nu + 1)
        value = nu * log(X / 2) - SpecialFunctions.loggamma(big(nu) + 1) + log(s0) - X
        Float64(value), Float64(nu / X + (X / 2) / (nu + 1) * s1 / s0 - 1)
    end
end
slope(nu, x) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(y -> rk_logbesselix(nu, y)),
                               Enzyme.Active, Enzyme.Active(x))[1][1]

# Where `besselix` underflows (snag hsgp-periodic-sq-692127c8): harmonic 71 at
# rho = 20, 59 at rho = 58, and points in each regime.
const UNDERFLOW = ((71, 1 / 20^2), (59, 1 / 58^2), (127, 1 / 20^2), (128, 0.3),
                   (500, 50.0), (2000, 2700.0), (3, 1e-120))
# Orders on both sides of the switch to Debye's expansion at 25, integer and
# not; arguments on both sides of the series' limit at 30.
const ORDERS = (0.0, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 24.0, 24.5, 24.999, 25.0, 26.0, 40.0, 57.3, 73.0, 100.0, 250.0)
const ARGUMENTS = (1e-6, 1e-3, 0.01, 0.68, 5.56, 12.0, 29.9, 30.0, 30.1, 50.0, 300.0, 713.0, 800.0, 2450.0, 1e5)

@kernel lb_scalar(nu::Float64, x::Float64) = begin
    result = rk_logbesselix(nu, x)
end
@kernel lb_vector(nu::Vector{Float64}, x::Vector{Float64}) = begin
    v = rk_logbesselix.(nu, x)
end
# The periodic HSGP weights' shape: one length scale, the harmonics data.
@kernel lb_weights(rho::Float64, h::Vector{Float64}) = begin
    a = 1 / (rho * rho)
    lp = sum(rk_logbesselix.(h, a))
end
# Integer orders, as BRM's periodic basis passes its harmonics (snag
# cpp-source-porta-bb2478fd): the series' `loggamma(nu + 1)` then has an
# integer operand.
@kernel lb_scalar_int(nu::Int, x::Float64) = begin
    result = rk_logbesselix(nu, x)
end
@kernel lb_weights_int(rho::Float64, h::Vector{Int}) = begin
    a = 1 / (rho * rho)
    lp = sum(rk_logbesselix.(h, a))
end

@testset "rk_logbesselix: finite where besselix underflows" begin
    for (nu, x) in UNDERFLOW
        @test SpecialFunctions.besselix(nu, x) == 0
        value, derivative = oracle(nu, x)
        @test rk_logbesselix(nu, x) ≈ value rtol = 1e-13
        @test rk_logbesselix(Float64(nu), x) === rk_logbesselix(nu, x)
        d = slope(nu, x)
        @test isfinite(d)
        @test d ≈ derivative rtol = 1e-10
    end
end

@testset "rk_logbesselix: log(besselix) where besselix is a normal float" begin
    for nu in ORDERS, x in ARGUMENTS
        b = SpecialFunctions.besselix(nu, x)
        b >= floatmin(Float64) || continue
        # SpecialFunctions (AMOS) and the recorded algorithm round independently.
        @test rk_logbesselix(nu, x) ≈ log(b) rtol = 1e-12 atol = 1e-15
        b1 = SpecialFunctions.besselix(nu + 1, x)
        b1 >= floatmin(Float64) || continue
        @test slope(nu, x) ≈ nu / x + b1 / b - 1 rtol = 1e-9 atol = 1e-14
    end
    # Against the oracle at points of each regime, also where the value is
    # near 0 (order 0, small x), where `log1p` of the series' tail keeps it.
    for (nu, x) in ((0.0, 1e-8), (0.0, 1e-3), (0.0, 0.5), (0.5, 2.0), (3.0, 29.0), (20.0, 31.0),
                    (24.9, 400.0), (0.0, 1e4), (25.0, 1e-3), (25.0, 60.0), (300.0, 1e3))
        value, derivative = oracle(nu, x)
        @test rk_logbesselix(nu, x) ≈ value rtol = 1e-13
        @test slope(nu, x) ≈ derivative rtol = 1e-10
    end
end

@testset "rk_logbesselix: edges, integers and domain" begin
    @test rk_logbesselix(0.0, 0.0) === 0.0
    @test rk_logbesselix(0, 0.0) === 0.0
    @test slope(0.0, 0.0) == -1.0
    for nu in (0.5, 1.0, 3.0, 30.0, 400.0)
        @test rk_logbesselix(nu, 0.0) == -Inf
        @test slope(nu, 0.0) == Inf
        @test rk_logbesselix(nu, Inf) == -Inf
    end
    @test isnan(rk_logbesselix(NaN, 1.0)) && isnan(rk_logbesselix(1.0, NaN))
    # An integer order or argument: the same value as the Float64 one.
    @test rk_logbesselix(3, 2) === rk_logbesselix(3.0, 2.0)
    @test (@inferred rk_logbesselix(3, 2.0)) === rk_logbesselix(3.0, 2.0)
    @test (@inferred rk_logbesselix(40.0, 2.0)) isa Float64
    for (nu, x) in ((-1.0, 2.0), (1.0, -2.0), (Inf, 2.0), (-2, 1.0))
        @test_throws DomainError rk_logbesselix(nu, x)
    end
    # A strictly typed kernel prepares and differentiates.
    weights = prepare(lb_weights; have = (:rho, :h), want = :lp, type_stability = :error)
    h = collect(0.0:127.0)
    for rho in (1.0, 20.0, 58.0)
        lp = weights(rho, h)
        @test isfinite(lp)
        a = 1 / rho^2
        @test lp ≈ sum(rk_logbesselix.(h, a)) rtol = 1e-14
        d = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(r -> weights(r, h)), Enzyme.Active, Enzyme.Active(rho))[1][1]
        @test isfinite(d)
        # d/drho = -2 / rho^3 * sum_j d/da log besselix(j, a)
        @test d ≈ -2 / rho^3 * sum(last(oracle(j, a)) for j in h) rtol = 1e-10
    end
end

@testset "rk_logbesselix: jax_source" begin
    src = jax_source(lb_weights; have = (:rho, :h), want = :lp)
    text = string(src)
    # The recorded algorithm, no library Bessel function: the series' and the
    # recurrence's loops stay runtime loops of fixed trip count, and the
    # harmonics are data, so the module does not depend on their number.
    @test !occursin("ive(", text) && !occursin("i0e", text)
    @test count("jax.lax.fori_loop(", text) >= 2
    if !rk_jax_available()
        @test_skip false
    else
        native = prepare(lb_weights; have = (:rho, :h), want = :lp)
        h = collect(0.0:127.0)
        for rho in (0.05, 0.9, 1.0, 20.0, 58.0)
            r = rk_jax_evaluate(src, "kernel", (rho, h); grad = true)
            @test isfinite(r.value) && isfinite(only(r.grad))
            @test r.value ≈ native(rho, h) rtol = 1e-13
            a = 1 / rho^2
            @test only(r.grad) ≈ -2 / rho^3 * sum(last(oracle(j, a)) for j in h) rtol = 1e-10
        end
        values = jax_source(lb_vector; have = (:nu, :x), want = :v)
        nu = Float64[n for n in ORDERS for _ in ARGUMENTS]
        x = Float64[x for _ in ORDERS for x in ARGUMENTS]
        append!(nu, Float64[first(p) for p in UNDERFLOW]); append!(x, Float64[last(p) for p in UNDERFLOW])
        push!(nu, 0.0, 3.0, 30.0, 2.0); push!(x, 0.0, 0.0, 0.0, Inf)
        got = rk_jax_evaluate(values, "kernel", (nu, x)).value
        @test all(isapprox(g, rk_logbesselix(n, y); rtol = 1e-13) || g == rk_logbesselix(n, y)
                  for (g, n, y) in zip(got, nu, x))
    end
end

function call_scalar(fn, nu, x, portable)
    portable || return Cint(0), ccall(fn, Cdouble, (Cdouble, Cdouble), nu, x)
    out = Ref(-7.0)
    ccall(fn, Cint, (Cdouble, Cdouble, Ref{Cdouble}), nu, x, out), out[]
end
function call_scalar_int(fn, nu, x, portable)
    portable || return Cint(0), ccall(fn, Cdouble, (Int64, Cdouble), nu, x)
    out = Ref(-7.0)
    ccall(fn, Cint, (Int64, Cdouble, Ref{Cdouble}), nu, x, out), out[]
end
function call_weights_int(fn, rho, h::Vector{Int64}, portable)
    portable || return Cint(0), ccall(fn, Cdouble, (Cdouble, Ptr{Int64}, Int64), rho, h, length(h))
    out = Ref(-7.0)
    ccall(fn, Cint, (Cdouble, Ptr{Int64}, Int64, Ref{Cdouble}), rho, h, length(h), out), out[]
end

@testset "rk_logbesselix: cpp_source" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            source = cpp_source(lb_scalar; want = :result, name = :logbesselix, runtime)
            # The recorded algorithm: the series' and the recurrence's loops
            # stay runtime loops.
            @test !occursin("cyl_bessel", source)
            @test count(r"for \(const int64_t rk_\w+ :", source) >= 2
            mktempdir() do dir
                file = joinpath(dir, "logbesselix.cpp"); library = joinpath(dir, "logbesselix." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    fn = Libdl.dlsym(handle, :logbesselix)
                    portable = runtime === :portable
                    for (nu, x) in (UNDERFLOW..., ((nu, x) for nu in ORDERS for x in ARGUMENTS)...,
                                    (0.0, 0.0), (3.0, 0.0), (30.0, 0.0), (2.0, Inf))
                        status, value = call_scalar(fn, Float64(nu), x, portable)
                        @test status == 0
                        # C's `lgamma` and Julia's `loggamma` may differ in the last bit.
                        expected = rk_logbesselix(nu, x)
                        @test isapprox(value, expected; rtol = 1e-14) || value == expected
                    end
                    status, value = call_scalar(fn, NaN, 1.0, portable)
                    @test status == 0 && isnan(value)
                    if portable
                        # A negative or infinite order or a negative argument
                        # is a math domain error (status 4); the output is left.
                        for (nu, x) in ((-1.0, 2.0), (1.0, -2.0), (Inf, 2.0))
                            @test call_scalar(fn, nu, x, true) == (4, -7.0)
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
        # Integer orders: the same values as native Julia, which computes them
        # as the Float64 orders.
        native_weights = prepare(lb_weights_int; have = (:rho, :h), want = :lp)
        for runtime in (:exceptions, :portable)
            portable = runtime === :portable
            source = cpp_source(lb_scalar_int; want = :result, name = :logbesselix_int, runtime) *
                     cpp_source(lb_weights_int; want = :lp, name = :lbw_int, runtime)
            mktempdir() do dir
                file = joinpath(dir, "logbesselix_int.cpp"); library = joinpath(dir, "logbesselix_int." * Libdl.dlext)
                write(file, source)
                flags = portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    fn = Libdl.dlsym(handle, :logbesselix_int)
                    for nu in (0, 1, 2, 3, 24, 25, 26, 71, 128, 500, 2000),
                        x in (0.0, 1e-3, 1 / 400, 0.3, 2.0, 29.9, 30.1, 50.0, 800.0, 2700.0, Inf)
                        status, value = call_scalar_int(fn, nu, x, portable)
                        @test status == 0
                        expected = rk_logbesselix(nu, x)
                        @test expected === rk_logbesselix(Float64(nu), x)
                        @test isapprox(value, expected; rtol = 1e-14) || value == expected
                    end
                    portable && @test call_scalar_int(fn, -2, 1.0, true) == (4, -7.0)
                    fn = Libdl.dlsym(handle, :lbw_int)
                    h = collect(0:127)
                    for rho in (0.05, 0.9, 1.0, 20.0, 58.0)
                        status, value = call_weights_int(fn, rho, h, portable)
                        @test status == 0
                        @test value ≈ native_weights(rho, h) rtol = 1e-13
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        # The gradient entry's `loggamma` rule brings in Boost.Math's digamma.
        boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
        flags = isempty(boost) ? String[] : ["-isystem", boost]
        # Float64 harmonics and integer ones, as BRM's periodic basis passes them.
        for (kernel, h) in ((lb_weights, collect(0.0:127.0)), (lb_weights_int, collect(0:127)))
            source = cpp_source(kernel; want = :lp, name = :lbw, runtime = :portable, gradient = :rho)
            mktempdir() do dir
                file, ll, ell = (joinpath(dir, "lbw" * ext) for ext in (".cpp", ".ll", ".e.ll"))
                write(file, source)
                run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions $flags -S -emit-llvm $file -o $ll`)
                log = joinpath(dir, "lbw.enzyme.log")
                ok = success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`;
                                      stderr = log))
                ok || error("static Enzyme failed:\n" * read(log, String))
                bc = joinpath(dir, "lbw.bc")
                run(`$opt -passes=default\<O2\> $ell -o $bc`)
                library = joinpath(dir, "lbw." * Libdl.dlext)
                run(`$clang -shared -fPIC $bc -o $library`)
                handle = Libdl.dlopen(library)
                try
                    fn = Libdl.dlsym(handle, :lbw_gradient)
                    native = prepare(kernel; have = (:rho, :h), want = :lp)
                    for rho in (0.05, 1.0, 20.0, 58.0)
                        value, drho = Ref(NaN), Ref(NaN)
                        status = h isa Vector{Float64} ?
                            ccall(fn, Cint, (Float64, Ptr{Float64}, Int64, Ref{Float64}, Ref{Float64}),
                                  rho, h, length(h), value, drho) :
                            ccall(fn, Cint, (Float64, Ptr{Int64}, Int64, Ref{Float64}, Ref{Float64}),
                                  rho, h, length(h), value, drho)
                        @test status == 0
                        @test value[] ≈ native(rho, h) rtol = 1e-13
                        @test isfinite(drho[])
                        a = 1 / rho^2
                        @test drho[] ≈ -2 / rho^3 * sum(last(oracle(j, a)) for j in h) rtol = 1e-10
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
