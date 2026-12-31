using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import MutatingFunctions
isdefined(@__MODULE__, :difference) || include("differences.jl")

module FreshDestinations
using ReactiveKernels, LinearAlgebra
using LogExpFunctions: softmax
const V = Vector{Float64}
const X = [0.5 1.0 -0.3; 0.2 0.1 2.0]
const CASES = (
    product = :(sum(mul!(zeros(2), X, q))),
    copied = :(sum(copyto!(zeros(3), q) .* q)),
    filled = :(sum(fill!(zeros(3), q[1]))),
    mapped = :(sum(map!(abs2, zeros(3), q))),
    normalized = :(sum(softmax(q) .* q)),
    rotated = :(sum(circshift(q, 1) .* q)),
    left = :(sum(lmul!(2.0, copy(q)))),
    added = :(sum(axpy!(2.0, q, copy(q)))),
    right = :(sum(rmul!(copy(q), q[1]))),
    appended = :(sum(append!([1.0], q))),
    pushed = :(sum(push!([1.0], q[1]))),
)
for (name, expression) in pairs(CASES)
    @eval @kernel $name(q::V) = begin
        lp::Float64 = $expression
    end
end

@kernel mapped_prefix(q::V, n::Int) = begin
    lp::Float64 = sum(sin.(map!(abs2, zeros(n), q)))
end
@kernel copied_prefix(q::V, n::Int) = begin
    lp::Float64 = sum(exp.(copyto!(zeros(n), q)))
end
@kernel product_size(q::V, A::Matrix{Float64}, n::Int) = begin
    lp::Float64 = sum(mul!(zeros(n), A, q))
end
@kernel unused(q::V, n::Int) = begin
    lp::Float64 = begin
        copyto!(zeros(n), q)
        q[1]
    end
end
@kernel guarded(q::V, n::Int) = begin
    lp::Float64 = n > 0 ? sum(copyto!(zeros(n), q)) : sum(q)
end
@kernel scaled(q::V) = begin
    lp::Float64 = sum(abs2, axpy!(q[1], q, copy(q)))
end
@kernel shifted(q::V, k::Int) = begin
    lp::Float64 = sum(sin.(circshift(q, k)) .* q)
end
@kernel shared(q::V) = begin
    lp::Float64 = begin
        x = copy(q)
        y = x
        sum(fill!(x, q[1])) + sum(y)
    end
end
overwrite(x) = sum(fill!(x, 1.0))
@kernel supplied(q::V) = begin
    lp::Float64 = overwrite(q)
end
struct Count
    data::V
end
Base.zeros(n::Count) = n.data
@kernel borrowed(q::V, n::Count) = begin
    lp::Float64 = sum(copyto!(zeros(n), q))
end
twice(x) = 2x
@kernel different_map(q::V) = begin
    lp::Float64 = sum(map!(twice, zeros(3), q))
end
end

@testset "an array made at the call" begin
    F = FreshDestinations
    for (name, expression) in pairs(F.CASES)
        @testset "$name" begin
            f = Core.eval(F, :(q -> $expression))
            kernel = getfield(F, name)
            g = gradient_kernel(kernel; active = :q)
            q = [0.5, -0.8, 1.5]
            ordinary = prepare(g)
            reused = prepare_nonallocating(g, q)
            for x in (q, reverse(q), q)
                original = copy(x)
                exact = Base.invokelatest(f, x)
                slope = difference(z -> Base.invokelatest(f, z), (x,), 1)
                for run in (ordinary, reused)
                    value, dx = run(x)
                    @test value ≈ exact
                    @test close_to(dx, slope; tolerance = 1e-8)
                    @test x == original
                end
            end
        end
    end
end

@testset "lengths at the time of the call" begin
    F = FreshDestinations
    q = [0.5, -0.8, 1.5]
    for (kernel, primal, lengths) in (
            (F.mapped_prefix, (x, n) -> sum(sin.(map!(abs2, zeros(n), x))), (0, 1, 3, 5)),
            (F.copied_prefix, (x, n) -> sum(exp.(copyto!(zeros(n), x))), (3, 5)),
            (F.shifted, (x, k) -> sum(sin.(circshift(x, k)) .* x), (-8, 0, 1, typemin(Int))))
        g = gradient_kernel(kernel; active = :q)
        ordinary = prepare(g)
        for n in lengths
            reused = prepare_nonallocating(g, q, n)
            for run in (ordinary, reused)
                value, slope = run(q, n)
                @test value ≈ primal(q, n)
                @test close_to(slope, difference(primal, (q, n), 1); tolerance = 1e-8)
            end
        end
    end
    product = gradient_kernel(F.product_size; active = (:q, :A))
    args = (q, F.X, 2)
    primal(x, A, n) = sum(mul!(zeros(n), A, x))
    for run in (prepare(product), prepare_nonallocating(product, args...))
        value, xbar, Abar = run(args...)
        @test value ≈ primal(args...)
        @test close_to(xbar, difference(primal, args, 1); tolerance = 1e-8)
        @test close_to(Abar, difference(primal, args, 2); tolerance = 1e-8)
    end
    @test_throws DimensionMismatch prepare(product)(q, F.X, 1)
    @test_throws BoundsError prepare(gradient_kernel(F.copied_prefix; active = :q))(q, 1)
    @test_throws BoundsError prepare(gradient_kernel(F.unused; active = :q))(q, 1)
    @test prepare(gradient_kernel(F.guarded; active = :q))(q, -1) == (sum(q), ones(3))
    scaled = gradient_kernel(F.scaled; active = :q)
    value, slope = prepare(scaled)(q)
    @test value ≈ sum(abs2, (1 + q[1]) .* q)
    @test close_to(slope, difference(x -> sum(abs2, (1 + x[1]) .* x), (q,), 1); tolerance = 1e-8)
end

@testset "the destination must belong to this call" begin
    for kernel in (FreshDestinations.shared, FreshDestinations.supplied, FreshDestinations.borrowed,
                   FreshDestinations.different_map)
        @test_throws GradientError gradient_kernel(kernel; active = :q)
    end
end
