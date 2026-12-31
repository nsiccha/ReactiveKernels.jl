# The rules that ReactiveKernels owns: `src/rules.jl`. Each gradient against
# Enzyme and against a central difference.

module Rules
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
using DifferentiationInterface: AutoEnzyme
import Enzyme, ReactiveKernelsJS
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module In64
const T = Float64
include("ruling.jl")
include("ruling_wide.jl")
end
module In32
const T = Float32
include("ruling.jl")
end

central(f, x::Vector) = map(eachindex(x)) do i
    h = cbrt(eps()) * max(1, abs(x[i]))
    up, down = copy(x), copy(x)
    up[i] += h
    down[i] -= h
    (f(up) - f(down)) / (up[i] - down[i])
end
slope_of(kernel, data) = gradient_kernel(kernel; active = :q, types = (; Dict(
    v => typeof(data) for v in (:y, :k, :at) if v in kernel.have_names)...))
function compare(kernel, q::Vector{T}, data) where {T}
    value, given = prepare(slope_of(kernel, data))(q, data)
    theirs, expected = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(q, data)
    @test typeof(value) === typeof(theirs) && given isa Vector{T}
    @test value ≈ theirs rtol = 16eps(T)
    @test given ≈ expected rtol = 64eps(T)
    density = prepare(kernel)
    T === Float64 && @test given ≈ central(x -> density(x, data), q) rtol = 1e-6
end

const NUMBERS = (:softplus, :softplus_nonpositive, :rules_and_their_steps, :softplus_of_all, :softplus_nonpositive_of_all,
    :value_of_the_author, :twice_the_same, :around_a_loop, :entries_in_a_loop, :written_over,
    :rules_and_their_steps_of_all, :by_function)
const GAMMAS = (:gammas, :gammas_of_all, :log_and_its_derivative, :logs_in_a_loop, :bent_once, :bent_of_all, :bent_in_a_loop)
@testset "rules: $name, $(M.T)" for M in (In64, In32), name in (NUMBERS..., (M === In64 ? GAMMAS : ())...)
    for q in (M.T[0.5, 1.25], M.T[3.5, 0.25]), y in (M.T[0.75, 0.5], M.T[2.5, 40.0])
        compare(getglobal(M, name), q, y)
    end
end
@testset "rules: with counts, $(M.T), $K" for M in (In64, In32), K in (Int, Int32, UInt8)
    for q in (M.T[0.5, 1.25], M.T[3.5, 0.25])
        foreach(k -> compare(M.rising_of_all, q, k), (K[0, 3], K[40, 1]))
        foreach(k -> compare(M.long_argument, q, k), (K[0, 3], K[40, 1]))
        foreach(k -> compare(M.one_shape, q, k), (K[2, 5], K[0, 7]))
        compare(M.by_index, q, K[2, 1, 2, 2])
        K === Int && foreach(k -> compare(M.rising, q, k), (0, 3, 40))
        K === Int && foreach(k -> compare(M.in_a_branch, q, k), (0, 1))
    end
end

@testset "rules: against the formula, where a tail rounds" begin
    slope = prepare(gradient_kernel(In64.softplus_of_all; active = :q))
    for x in (0.0, -0.0, 40.0, -40.0, 800.0, -800.0, Inf, -Inf)
        value, given = slope([x], [1.0])
        @test value == (x > 0 ? x + log1p(exp(-x)) : log1p(exp(x)))
        @test only(given) ≈ 1 / (1 + exp(-x)) rtol = 4eps()
    end
    value, given = slope([NaN, 1.0], [1.0, 1.0])
    @test isnan(value) && isnan(given[1]) && given[2] ≈ 1 / (1 + exp(-1.0))
end
@testset "rules: no entry and one, $(M.T)" for M in (In64, In32)
    for name in (:softplus_of_all, :softplus_nonpositive_of_all, :by_function)
        slope = prepare(gradient_kernel(getglobal(M, name); active = :q))
        if name === :by_function
            # Julia has no empty sum for sum(rk_log1pexp, q). Only the dotted forms below give zero.
            @test_throws "reducing over an empty collection" prepare(M.by_function)(M.T[], M.T[])
            @test_throws "reducing over an empty collection" slope(M.T[], M.T[])
            @test_throws ArgumentError slope(M.T[], M.T[])
        else
            @test slope(M.T[], M.T[]) == (0, M.T[])
        end
        compare(getglobal(M, name), M.T[0.5], M.T[0.75])
    end
    @test last(prepare(slope_of(M.by_index, [1]))(M.T[0.5, 1.0], Int[])) == M.T[0, 0]
    @test last(prepare(slope_of(M.rising_of_all, [1]))(M.T[], Int[])) == M.T[]
end

# One call of a gradient in the form that runs on a GPU, and what a second one allocates.
bytes(m, numbers, results, inputs) = kept_bytes(launch!, m, numbers, results, inputs)
function on_device(kernel, q::V, data) where {T,V<:Vector{T}}
    g = slope_of(kernel, data)
    second = kernel.have_names[2]
    once = Procedure(:once; inputs = Pair{Symbol,DataType}[:q => V, second => typeof(data)], outputs = (:lp, :slope),
        body = [Call((:lp, :slope), KernelCallee(g; want = (:lp, :q_bar)), (:q, second))])
    p = update_in_place(once)
    m = prepare_device(p, 1; storage = storage_needed(p, q, data))
    column(x) = x isa Vector ? reshape(x, :, 1) : [x]
    L = typeof(first(prepare(g)(q, data)))
    results, inputs = (zeros(L, 1), zeros(T, length(q), 1)), (column(q), column(data))
    numbers = [-1]
    @test all(iszero, launch!(m, numbers, results, inputs))
    bytes(m, numbers, results, inputs)
    @test bytes(m, numbers, results, inputs) == 0
    results[1][1], results[2][:, 1]
end
@testset "rules: other targets, $name" for name in (NUMBERS..., :gammas_of_all, :rising_of_all, :long_argument, :one_shape)
    data = name in (:rising_of_all, :long_argument, :one_shape) ? [3, 0] : [0.75, 0.5]
    kernel, q = getglobal(In64, name), [0.5, 1.25]
    value, slope = prepare(slope_of(kernel, data))(q, data)
    close((v, s)) = isapprox(v, value; rtol = 16eps()) && isapprox(s, slope; rtol = 32eps())
    @test close(on_device(kernel, q, data))
    # The gamma functions have no JavaScript.
    name in NUMBERS && ReactiveKernelsJS.default_node() !== nothing &&
        @test close(only(ReactiveKernels.js_run(ReactiveKernels.js_source(slope_of(kernel, data); name = :f), :f, [(q, data)])).value)
end
end
