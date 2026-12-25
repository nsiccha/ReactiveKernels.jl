# `y::T = x` holds in Julia for every assignment of `y` in its scope, also one before that line or
# in the other arm of a branch, and a `let` or a loop has names of its own. Each block stands
# against the same text run by Julia, its slope against the one written beside it, then Enzyme's.
module DeclaredTypes
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using DifferentiationInterface: AutoEnzyme
using MutatingFunctions
import Enzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")

# The block, and its slope at `x`. `k` is 100_000: `n * n` for the `Int` `n = k * k` wraps around.
const BLOCKS = [
    :(begin; n::Float64 = 0; n = k * k; n * n * x; end) => 1e20,
    :(begin; local n::Float64; n = k * k; n * n * x; end) => 1e20,
    :(begin; (n::Float64, m) = (0, 1); n = k * k; n * n * m * x; end) => 1e20,
    :(begin; (; n::Float64) = (; n = 0); n = k * k; n * n * x; end) => 1e20,
    :(begin; n = k * k; z = n * n; n::Float64 = 1; z * x + n; end) => 1e20,
    :(begin; if k > 0; n = k * k; else; n::Float64 = 1; end; n * n * x; end) => 1e20,
    :(begin; if x > 0; n = k * k; else; n::Float64 = 1; end; n * n * x; end) => 1e20,
    :(begin; k > 0 && (n::Float64 = 1; true); n = k * k; n * n * x; end) => 1e20,
    :(begin; n = k * k; let; n::Float64 = 1; end; n = k * k; n * n * x; end) => 1e20,
    :(begin; T = Float32; n::T = 1; T = Float64; n = k * k; n * n * x; end) => 1e20,
    :(begin; n::Float64 = 0; n += k * k; n * n * x; end) => 1e20,
    :(begin; y::Float32 = x; y = x / 3; Float64(y); end) => 1 / 3,
    :(begin; y::Float32 = x; y = x / 3; x * (y isa Float32); end) => 1.0,
    :(begin; y = x / 3; z = y; y::Float32 = x; Float64(z) + (z isa Float32); end) => 1 / 3,
    :(begin; if x > 1; y::Float32 = x; else; y = x / 3; end; Float64(y); end) => 1 / 3,
    :(begin; y::Float32 = x; s = y; for i in 1:2; y = x / 3; s += y; end; Float64(s); end) => 1 + 2 / 3,
    :(begin; s = 0.0; for i in 1:2; y::Float32 = x; y = x / 3; s += y; end; s; end) => 2 / 3,
    # An assignment has the value on its right, before it is converted.
    :(begin; y::Float32 = 0; y = x / 3; end) => 1 / 3,
    :(begin; y::Float32 = 0; a = (y = x / 3); a; end) => 1 / 3,
    :(begin; y::Float32 = 0; a = y = x / 3; a; end) => 1 / 3,
    :(begin; y::Float32 = 0; a = (y += x / 3); a + (a isa Float32); end) => 1 / 3,
    :(begin; y::Float32 = 0; if x > 0; y = x / 3; else; y = x; end; end) => 1 / 3,
    :(begin; y::Float32 = 0; let; y = x / 3; end; end) => 1 / 3,
    :(begin; y::Float32 = 0; a, z = (y, w) = (x / 3, x); a + z; end) => 4 / 3,
    # The `y` of a named tuple is no name of the block.
    :(begin; p = (y = 1, z = 2); s = 0.0; for i in 1:1; y::Float32 = 1; s += y; end; for i in 1:1; y = x / 3; s += y; end; s * p.y; end) => 1 / 3,
    # Names of their own, which the type does not hold for.
    :(begin; local y::Float32 = 1; let y = x / 3; y; end; end) => 1 / 3,
    :(begin; y::Float32 = 1; let; local y = x / 3; y; end; end) => 1 / 3,
    :(begin; y::Float32 = 1; s = 0.0; for i in 1:2; local y = x / 3; s += y; end; s; end) => 2 / 3,
    :(begin; s = 0.0; for i in 1:2; y::Float32 = 1; s += y; end; let; y = x / 3; s += y; end; s; end) => 1 / 3,
    :(begin; let y::Float32 = x; y = x / 3; Float64(y); end; end) => 1 / 3,
    :(begin; let y = x / 3, z = y; y::Float32 = 1; Float64(z) + (z isa Float32); end; end) => 1 / 3,
    :(begin; let; y::Float32 = x; y = x / 3; Float64(y); end; end) => 1 / 3,
    # An argument has the type from its next assignment on.
    :(begin; z = x; x::Float32 = x / 3; x = x * 2; z + Float64(x); end) => 1 + 2 / 3,
]

module Kernels end
Core.eval(Kernels, :(using ReactiveKernels))
in_julia(block) = Core.eval(Kernels, Expr(:(=), Expr(:call, gensym(:block), :x, :k), Expr(:let, Expr(:block), block)))
kernel_of(block) = Core.eval(Kernels, :(@kernel $(gensym(:kernel))(x::Float64, k::Int) = begin; lp::Float64 = $block; end))
theirs(kernel, args...) = Base.invokelatest(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :x, want = :lp), args...)

@testset "a declared type: $(replace(string(Base.remove_linenums!(copy(block))), r"\s+" => " "))" for (block, slope) in BLOCKS
    x, k = 0.4, 100_000
    f, kernel = in_julia(block), kernel_of(block)
    value, ours = Base.invokelatest(prepare(gradient_kernel(kernel; active = :x, want = :lp)), x, k)
    @test value === Float64(Base.invokelatest(f, x, k))
    like_enzyme(([ours],), ([last(theirs(kernel, x, k))],), ([slope],); tolerance = 1e-7, size_of = x -> abs.(x))
end

# In a function that is called, too, and in the function of an operation.
ReactiveKernels.@traceable function wide(x, k)
    n::Float64 = 0
    n = k * k
    n * n * x
end
@kernel called(x::Float64, k::Int) = begin
    lp::Float64 = wide(x, k)
end
@testset "a declared type in a function" begin
    value, slope = prepare(gradient_kernel(called; active = :x, want = :lp))(0.4, 100_000)
    @test value === wide(0.4, 100_000) === 4e19
    @test slope === 1e20
end
@testset "a declared type that is refused" begin
    # Julia gives the variable of the loop the type from its first line on.
    kernel = kernel_of(:(begin; s = 0.0; for i in 1:3; s += x * i / 3; i::Float32 = i; end; s; end))
    @test_throws "a type declared for the variable of a loop" gradient_kernel(kernel; active = :x, want = :lp)
end
end
