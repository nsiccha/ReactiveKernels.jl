module ChineseRestaurantProcessTests
using Test, Libdl, ReactiveKernels, ReactiveKernelsCpp
import ReactiveKernelsJS
using ReactiveKernels: js_source, js_run
using ReactiveKernelsDistributionKernels.DistributionKernelSources:
    chinese_restaurant_process, chinese_restaurant_process_logdensity
import Enzyme, SpecialFunctions
import DifferentiationInterface as DI
include("../../ReactiveKernelsJAX/test/jax_python.jl")
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

@kernel crp_density(alpha::Float64, observed::Vector{Int}, n::Int) = begin
    value = chinese_restaurant_process(alpha, n).logpdf(observed)
    return value
end
@kernel crp_events(events::Vector{Vector{Int}}, n::Int, alpha::Float64) = begin
    scores = plate(events, Ref(n), Ref(alpha)) do z, n, a
        chinese_restaurant_process(a, n).logpdf(z)
    end
    return sum(scores)
end

# Every partition of 1:n, as labels in order of first appearance.
partitions(n) = n == 0 ? [Int[]] :
    [[z; k] for z in partitions(n - 1) for k in 1:(maximum(z; init = 0) + 1)]
# One table opens every `every` customers; the others sit down at various ones.
function seated(n; every = 3)
    open = [cld(i, every) for i in 1:n]
    return canonical([i % every == 1 ? open[i] : 1 + (7i) % open[i] for i in 1:n])
end
function canonical(z)
    names = Dict{Int,Int}()
    return [get!(names, k, length(names) + 1) for k in z]
end

# The stated formula and its derivative in alpha, at the exact Float64 alpha.
reference(z, alpha) = setprecision(BigFloat, 2400) do
    n, a = length(z), big(alpha)
    sizes = [count(==(k), z) for k in 1:maximum(z; init = 0)]
    lg, psi = SpecialFunctions.loggamma, SpecialFunctions.digamma
    # The rising factorial as a product: loggamma(a + n) - loggamma(a).
    rising = sum(log(a + j) for j in 0:(n - 1); init = big(0.0))
    slope = sum(1 / (a + j) for j in 0:(n - 1); init = big(0.0))
    value = length(sizes) * log(a) - rising +
        sum(log(big(factorial(big(m - 1)))) for m in sizes; init = big(0.0))
    Float64(value), Float64(length(sizes) / a - slope)
end
# Customers sit down one at a time.
function sequential(z, alpha)
    total, sizes = 0.0, Int[]
    for (i, k) in enumerate(z)
        if k > length(sizes)
            push!(sizes, 1)
            total += log(alpha)
        else
            total += log(sizes[k])
            sizes[k] += 1
        end
        total -= log(alpha + i - 1)
    end
    return total
end

const BACKEND = DI.AutoEnzyme(; mode = Enzyme.Reverse)

@testset "Chinese restaurant process: every partition" begin
    density = prepare(chinese_restaurant_process_logdensity)
    for (n, bell) in zip(0:8, (1, 1, 2, 5, 15, 52, 203, 877, 4140))
        all_labels = partitions(n)
        @test length(all_labels) == bell
        for alpha in (0.05, 1.0, 2.7, 40.0)
            values = [density(z, alpha, n) for z in all_labels]
            @test sum(exp, values) ≈ 1 rtol = 1e-12
            @test values ≈ [first(reference(z, alpha)) for z in all_labels] rtol = 1e-12 atol = 1e-13
            @test values ≈ [sequential(z, alpha) for z in all_labels] rtol = 1e-12 atol = 1e-13
        end
    end
    @test density(Int[], 1.3, 0) === 0.0
end

@testset "Chinese restaurant process: support and errors" begin
    density = prepare(chinese_restaurant_process_logdensity)
    for z in ([2, 1, 1], [0, 1, 1], [1, 3, 2], [1, 2, 4], [1, 0, 1], [1, -1, 2], [1, 1, 3],
            [1, typemax(Int), 1], [1, typemin(Int), 1], [1.0, 1.5, 2.0], [1.0, NaN, 1.0],
            [1.0, Inf, 1.0], [1.0, -Inf, 1.0], [1.0, 1e300, 1.0])
        @test density(z, 1.3, 3) == -Inf
        # Labels outside the support have no slope in alpha.
        @test DI.derivative(a -> density(z, a, 3), BACKEND, 1.3) == 0
    end
    # Once a label is refused, later ones cannot make the vector valid again.
    @test density([2, 1, 2, 3], 1.3, 4) == -Inf
    @test density([1, 3, 1, 2, 3], 1.3, 5) == -Inf
    # Whole numbers stored as floating point are labels.
    @test density([1.0, 2.0, 1.0], 1.3, 3) == density([1, 2, 1], 1.3, 3)
    for (z, n) in (([1, 1], 3), ([1, 1, 2, 2], 3), (Int[], 1), ([1], 0))
        @test_throws DimensionMismatch density(z, 1.3, n)
    end
    for alpha in (0.0, -0.0, -1.0, NaN, Inf, -Inf)
        @test_throws DomainError density([1, 1, 2], alpha, 3)
    end
    @test_throws DomainError density(Int[], 1.3, -1)
end

@testset "Chinese restaurant process: derivative in alpha" begin
    density = prepare(chinese_restaurant_process_logdensity)
    for n in (1, 2, 7, 64, 65, 66, 300),
            z in (ones(Int, n), collect(1:n), seated(n), seated(n; every = 11)),
            alpha in (1e-300, 1e-9, 0.3, 1.0, 5.0, 255.5, 1e6, 1e12, 1e17)
        saved = copy(z)
        value, slope = reference(z, alpha)
        tol = 64 * eps() * (n + 1) * max(1, abs(log(alpha)))
        @test density(z, alpha, n) ≈ value rtol = 1e-13 atol = tol
        g = DI.derivative(a -> density(z, a, n), BACKEND, alpha)
        @test alpha * g ≈ alpha * slope rtol = 1e-12 atol = tol
        @test z == saved
    end
    # One cluster at a small concentration: K / alpha and digamma(alpha)
    # cancel to -sum(1 / j), which the formula as written loses.
    g = DI.derivative(a -> density(ones(Int, 10), a, 10), BACKEND, 1e-30)
    @test g ≈ -sum(1 / j for j in 1:9) rtol = 1e-14
end

# A label vector that counts how often an entry is read.
struct CountedLabels <: AbstractVector{Int}
    labels::Vector{Int}
    reads::Base.RefValue{Int}
end
Base.size(z::CountedLabels) = size(z.labels)
Base.getindex(z::CountedLabels, i::Int) = (z.reads[] += 1; z.labels[i])

@testset "Chinese restaurant process: linear cost and one program" begin
    density = prepare(chinese_restaurant_process_logdensity)
    for n in (10, 1000, 100_000), z in (ones(Int, n), collect(1:n))
        counted = CountedLabels(z, Ref(0))
        @test density(counted, 1.3, n) == density(z, 1.3, n)
        @test counted.reads[] == n
    end
    # Bound labels leave the same program for every length and cluster count.
    bodies = map(((1, 1), (5, 2), (64, 64), (500, 40))) do (n, clusters)
        z = min.(1:n, clusters)
        f = prepare(crp_density; bound = (; observed = collect(z), n))
        @test f(1.3) ≈ first(reference(z, 1.3)) rtol = 1e-12
        string(Base.remove_linenums!(deepcopy(code_expr(f))))
    end
    @test allequal(length.(bodies))
    # Binding computes the cluster sizes; evaluations do not count again.
    @test !any(occursin("_crp_sizes", body) for body in bodies)
    # Many partitions that share one concentration, data bound.
    for count in (1, 64)
        events = [isodd(i) ? [1, 1, 2, 1, 3] : [1, 2, 2, 2, 2] for i in 1:count]
        f = prepare(crp_events; bound = (; events, n = 5))
        for alpha in (0.4, 3.0)
            @test f(alpha) ≈ sum(first(reference(z, alpha)) for z in events) rtol = 1e-12
            @test DI.derivative(f, BACKEND, alpha) ≈
                sum(last(reference(z, alpha)) for z in events) rtol = 1e-11
        end
    end
end

const CASES = [(alpha, z, length(z)) for alpha in (0.05, 1.3, 400.0)
    for z in ([1], [1, 1, 2, 1, 3], [1, 2, 3, 4], ones(Int, 6), seated(90), [1, 3, 2], [2, 1])]

@testset "Chinese restaurant process: JAX" begin
    native = prepare(crp_density)
    source = jax_source(crp_density; want = :value)
    emitted = [string(jax_source(crp_density; want = :value, data = (; observed = z, n = length(z))))
        for z in (ones(Int, 3), collect(1:40), seated(200))]
    @test allequal(count("\ndef ", text) for text in emitted)
    @test allequal(count("jax.lax.", text) for text in emitted)
    if rk_jax_available()
        for args in CASES
            result = rk_jax_evaluate(source, :kernel, args; grad = :joint)
            density = native(args...)
            @test result.value ≈ density rtol = 1e-12 atol = 1e-12
            @test result.joint_value ≈ density rtol = 1e-12 atol = 1e-12
            slope = isfinite(density) ? last(reference(args[2], args[1])) : 0.0
            @test result.grad ≈ slope rtol = 1e-10 atol = 1e-12
        end
    else
        @test_skip false
    end
end

@testset "Chinese restaurant process: JavaScript" begin
    source = js_source(crp_density)
    if ReactiveKernelsJS.default_node() !== nothing
        native = prepare(crp_density)
        for (args, result) in zip(CASES, js_run(source, :kernel, CASES))
            @test result.error === nothing
            @test result.value ≈ native(args...) rtol = 1e-12 atol = 1e-12
        end
    else
        @test_skip false
    end
end

@testset "Chinese restaurant process: C++" begin
    compiler = Sys.which("c++")
    # `logrising` brings in Boost.Math's digamma.
    boost_flags, boost = cpp_boost(DIGAMMA_HEADER; compiler)
    native = prepare(crp_density)
    for runtime in (:exceptions, :portable)
        source = cpp_source(crp_density; name = :crp, runtime)
        @test occursin("for (", source)
        # No branch token is left (`test_cpp_rule_adapters.jl`); no compiler needed.
        @test !occursin(r"[\x01\x02]", source)
        boost || (@test_skip cpp_boost_skip(DIGAMMA_HEADER); continue)
        mktempdir() do dir
            file, library = joinpath(dir, "crp.cpp"), joinpath(dir, "crp." * Libdl.dlext)
            write(file, source)
            flags = [boost_flags; runtime === :portable ? ["-fno-exceptions"] : String[]]
            run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                fn, out = Libdl.dlsym(handle, :crp), Ref(0.0)
                for (alpha, z, n) in [CASES; (1.3, Int[], 0)]
                    labels = Int64.(z)
                    actual = if runtime === :portable
                        @test ccall(fn, Cint, (Cdouble, Ptr{Int64}, Int64, Int64, Ref{Cdouble}),
                            alpha, labels, length(labels), n, out) == 0
                        out[]
                    else
                        ccall(fn, Cdouble, (Cdouble, Ptr{Int64}, Int64, Int64),
                            alpha, labels, length(labels), n)
                    end
                    @test actual ≈ native(alpha, z, n) rtol = 1e-12 atol = 1e-12
                    @test labels == z
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
end
