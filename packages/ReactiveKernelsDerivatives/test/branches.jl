# Branches: names assigned in an arm, checks that throw, and which arm runs. Each
# gradient against Enzyme and against a central difference.

module Branches
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme

module In64
const T = Float64
include("branching.jl")
end
module In32
const T = Float32
include("branching.jl")
end

central(f, x::Vector) = map(eachindex(x)) do i
    h = cbrt(eps()) * max(1, abs(x[i]))
    up, down = copy(x), copy(x)
    up[i] += h
    down[i] -= h
    (f(up) - f(down)) / (up[i] - down[i])
end

@testset "branches: $name, $(M.T)" for M in (In64, In32), T in (M.T,), (name, ks) in (
        :two_names => (1, 0, -1), :only_when => (0, 1, 2), :arrays_in_arms => (1, 0), :checked_first => (0, 1),
        :throws_in_an_arm => (1, 0), :log_or_zero => (1,), :entry_at_an_index => (0, 1))
    kernel = getglobal(M, name)
    slope = prepare(gradient_kernel(kernel; active = :q))
    reference = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    density = prepare(kernel)
    for k in ks, q in (T[0.5, 1.25], T[1.5, 0.25])
        value, given = slope(q, k)
        @test typeof(value) === T && given isa Vector{T}
        theirs, expected = reference(q, k)
        @test value ≈ theirs rtol = 8eps(T)
        @test given ≈ expected rtol = 16eps(T)
        T === Float64 && @test given ≈ central(x -> density(x, k), q) rtol = 1e-7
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

@testset "branches: refused by name" begin
    @test_throws "`only_here` is not set in every arm" gradient_kernel(In64.not_in_every_arm; active = :q)
    @test_throws "`s` is a Float64 after one arm" gradient_kernel(In64.of_two_types; active = :q)
end
end
