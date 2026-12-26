# Branches: names assigned in an arm, checks that throw, and which arm runs. Each
# gradient against Enzyme and against a central difference.

module Branches
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
using DifferentiationInterface: AutoEnzyme
import Enzyme, ReactiveKernelsJS
import ReactiveKernelsWGSL
isdefined(@__MODULE__, :difference) || include("differences.jl")

module In64
const T = Float64
include("branching.jl")
end
module In32
const T = Float32
include("branching.jl")
end

central(f, x::Vector{T}) where {T} = map(eachindex(x)) do i
    h = cbrt(eps(T)) * max(1, abs(x[i]))
    up, down = copy(x), copy(x)
    up[i] += h
    down[i] -= h
    (f(up) - f(down)) / (up[i] - down[i])
end

@testset "branches: $name, $(M.T)" for M in (In64, In32), T in (M.T,), (name, ks) in (
        :two_names => (1, 0, -1), :only_when => (0, 1, 2), :arrays_in_arms => (1, 0), :checked_first => (0, 1),
        :throws_in_an_arm => (1, 0), :log_or_zero => (1,), :entry_at_an_index => (0, 1),
        :after_a_check => (0, 1), :fails_with_a_value => (0,), :whole_numbers => Int32.((3, 0)))
    kernel = getglobal(M, name)
    slope = prepare(gradient_kernel(kernel; active = :q))
    reference = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    density = prepare(kernel)
    for k in ks, q in (T[0.5, 1.25], T[1.5, 0.25])
        value, given = slope(q, k)
        @test typeof(value) === T && given isa Vector{T}
        @test value ≈ density(q, k) rtol = 8eps(T)
        like_enzyme((given,), (last(reference(q, k)),), (central(x -> density(x, k), q),); tolerance = 16eps(T), known = T === Float64 ? 1e-7 : 1e-2)
    end
end

@testset "branches: what is not taken does not run" begin
    slope = prepare(gradient_kernel(In64.log_or_zero; active = :q))
    @test slope([-1.0, 2.0], 1) == (2.0, [0.0, 1.0])
    @test slope([0.0, 2.0], 1) == (2.0, [0.0, 1.0])
    @test isequal(slope([NaN, 2.0], 1), (2.0, [0.0, 1.0]))
    checked = gradient_kernel(In64.checked_first; active = :q)
    for want in ((:lp, :q_bar), :q_bar)
        @test_throws DomainError prepare(checked; want)([0.5, 1.0], -1)
        @test_throws ErrorException prepare(checked; want)([2.0e3, 1.0], 1)
    end
    @test_throws ArgumentError prepare(gradient_kernel(In64.throws_in_an_arm; active = :q))([0.5, 1.0], -1)
end

@testset "branches: an entry that only the other arm reads, $(M.T)" for M in (In64, In32)
    T = M.T
    lazy, empty = (prepare(gradient_kernel(k; active = :q)) for k in (M.third_or_first, M.first_or_none))
    @test lazy(T[1, 2], 0) == (2, T[4, 1])
    @test lazy(T[1, 2, 3], 1) == (12, T[0, 6, 4])
    @test_throws BoundsError lazy(T[1, 2], 1)
    @test empty(T[], -2) == (-2, T[])
    @test empty(T[3, 5], 1) == (6, T[2, 0])
    failing = prepare(gradient_kernel(M.first_or_failure; active = :q))
    @test failing(T[3, 5], 1) == (15, T[5, 3])
    @test_throws DomainError failing(T[], 0)
end

@testset "branches: checks in front of a function, whole numbers, small arrays" begin
    checked = gradient_kernel(In64.after_a_check; active = :q)
    for want in ((:lp, :q_bar), :q_bar)
        @test_throws DomainError prepare(checked; want)([0.5, 1.0], -1)
        # The root of a negative number throws, though nobody reads it.
        @test_throws DomainError prepare(checked; want)([0.5, -1.0], 1)
        @test_throws DomainError prepare(gradient_kernel(In64.fails_with_a_value; active = :q); want)([0.5, 1.0], -1)
    end
    before = gradient_kernel(In64.computed_before; active = :q)
    @test prepare(before)([0.5, 1.0], 2) == (1.0, [2.0, 0.0])
    for want in ((:lp, :q_bar), :q_bar)
        @test_throws DomainError prepare(before; want)([0.5, -1.0], 1)
        @test_throws BoundsError prepare(before; want)([0.5, 1.0], 3)
    end
    own = gradient_kernel(In64.lines_of_their_own; active = :q)
    @test prepare(own)([0.5, 1.0], 0) == (1.0, [2.0, 0.0])
    for want in ((:lp, :q_bar), :q_bar), (q, k) in (([0.5, -1.0], 0), ([0.5, 1.0], -1))
        @test_throws DomainError prepare(own; want)(q, k)
    end
    nested = prepare(gradient_kernel(In64.third_in_an_arm; active = :q))
    @test nested([1.0, 2.0], 0) == (1.0, [1.0, 0.0])
    @test nested([1.0, 2.0, 3.0], 1) == (6.0, [0.0, 0.0, 2.0])
    # In 32 bits 50_000^2 is -1794967296.
    @test prepare(gradient_kernel(In64.whole_numbers; active = :q))([0.5, 3.0], Int32(50_000)) == (1.25e9, [2.5e9, 0.0])
    arrays = prepare(gradient_kernel(In64.arrays_in_arms; active = :q))
    for k in (0, 1)
        @test arrays(Float64[], k) == (0.0, Float64[])
        @test last(arrays([0.5], k)) ≈ (k == 1 ? [2.0] : [1.5 * exp(0.5)]) rtol = 4eps()
    end
end

# One call of a gradient in the form that runs on a GPU, and what a second one allocates.
@noinline bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)
function on_device(g, q::V, k::Int) where {T,V<:Vector{T}}
    once = Procedure(:once; inputs = Pair{Symbol,DataType}[:q => V, :k => Int], outputs = (:lp, :slope),
        body = [Call((:lp, :slope), KernelCallee(g; want = (:lp, :q_bar)), (:q, :k))])
    p = update_in_place(once)
    m = prepare_device(p, 1; storage = storage_needed(p, q, k))
    results, inputs = (zeros(T, 1), zeros(T, length(q), 1)), (reshape(q, :, 1), [k])
    numbers = [-1]
    @test all(iszero, launch!(m, numbers, results, inputs))
    bytes(m, numbers, results, inputs)
    @test bytes(m, numbers, results, inputs) == 0
    results[1][1], results[2][:, 1]
end
@testset "branches: other targets, $name" for name in (:two_names, :only_when, :arrays_in_arms, :log_or_zero, :entry_at_an_index,
        :first_or_none)
    for M in (In64, In32), k in (0, 1)
        g, q = gradient_kernel(getglobal(M, name); active = :q), M.T[0.5, 1.25]
        value, slope = prepare(g)(q, k)
        close((v, s)) = isapprox(v, value; rtol = 8eps(M.T)) && isapprox(s, slope; rtol = 16eps(M.T))
        @test close(on_device(g, q, k))
        M === In64 && ReactiveKernelsJS.default_node() !== nothing &&
            @test close(only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, k)])).value)
    end
end

# A check of the author's fails in the gradient as it does in the kernel.
isdefined(@__MODULE__, :rk_wgsl_available) || include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
@testset "branches: a check in other targets, $name" for (name, failure) in (:checked_first => "DomainError",
        :after_a_check => "DomainError", :throws_in_an_arm => "ArgumentError")
    g, q = gradient_kernel(getglobal(In64, name); active = :q), [0.5, 1.25]
    value, slope = prepare(g)(q, 1)
    close((v, s), T) = isapprox(v, value; rtol = 8eps(T)) && isapprox(s, slope; rtol = 16eps(T))
    @test close(on_device(g, q, 1), Float64)
    @test_throws failure on_device(g, q, -1)
    if ReactiveKernelsJS.default_node() !== nothing
        good, bad = ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, 1), (q, -1)])
        @test close(good.value, Float64)
        @test bad.value === nothing && bad.error == failure
    end
    kernel, q = getglobal(In32, name), Float32[0.5, 1.25]
    g = gradient_kernel(kernel; active = :q)
    if name === :checked_first
        # Its message holds a number, and a shader has no text: the kernel does not
        # print either.
        @test_throws "in a branch or a loop" wgsl_source(kernel, q, 1)
        @test_throws "in a branch or a loop" wgsl_source(g, q, 1)
    else
        source = wgsl_source(g, q, 1)
        if rk_wgsl_available(source)
            got(k) = rk_wgsl_evaluate(source, (; q, k = [k]), 1)
            good, bad = got(1), got(-1)
            @test all(iszero, good["failures"]) && close((only(good["lp"]), good["q_bar"]), Float32)
            @test !all(iszero, bad["failures"])
        else
            @warn "no Chrome with WebGPU: the shader was printed and did not run"
            @test_broken false
        end
    end
end

@testset "branches: refused by name" begin
    @test_throws "`push!` changes what it is given" gradient_kernel(In64.prints_nobody_reads; active = :q)
    @test_throws "the result of `println.` is not used" gradient_kernel(In64.prints_every_entry; active = :q)
    @test_throws "`only_here` is not set in every arm" gradient_kernel(In64.not_in_every_arm; active = :q)
    @test_throws "`s` is a Float64 after one arm" gradient_kernel(In64.of_two_types; active = :q)
end
end
