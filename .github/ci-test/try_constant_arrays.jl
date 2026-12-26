# A copy without Enzyme and without the memory of a call.
# A function of the author's or of Julia's under a dot, given an array that is a constant of the module. It has an
# entry for each of that array's, whether the function reads it or not, as with an array handed in.
using Test, ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions
isdefined(@__MODULE__, :difference) || include("differences.jl")
no_enzyme(xs...; ks...) = nothing

module ConstantArrays
using ReactiveKernels
using ReactiveKernels: _rk_logrising as rising
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
const counts = [2, 0, 3]
const y, X, few, none = [1.1, 0.4, -0.6], [0.5 1.0 -0.3; 0.2 0.1 2.0], Float32[1.5, 0.25, 2.0], Float64[]
changing = [1.0, 2.0, 3.0]
twice(a, b, c) = 2a
other(a, b) = b * b
of_one(a, b) = length(a) * sum(a) * b
arms(a, b) = a > 0.5 ? b * a : b
logs(a, b) = log(b)
chosen(a, b) = b > 0 ? b^2 : -b
# What a function does with the type of an entry.
kind(a, b) = kind_of(a, b)
kind_of(a, b::Real) = a
kind_of(a, b) = 3a
counted(a, b) = a * length(b)
typed(a, b) = typeof(b) === Float64 ? a : 3a
elements(a, b) = b isa Number ? a * one(eltype(b)) : 3a
const LINES = split("""
    sum(twice.(y[1:1], y, q[1])) * q[2]
    sum(twice.(q[1:2], X, 1.0))
    sum(twice.(q[1], y, y))
    sum(twice.(q[1], X, 1.0)) * q[2]
    sum(twice.(y, y', q[1])) * q[3]
    sum(twice.(q[1], few, 1.0))
    sum(twice.(q, y, 1.0))
    length(twice.(q[1], y, 1.0)) * q[2]
    begin; v = zeros(3); v .= twice.(y[1:1], y, 1.0); sum(v .* q); end
    begin; s = 0.0; for i in 1:2; s += sum(twice.(q[i], y, 1.0)); end; s; end
    sum(twice.(q[1], none, 1.0)) + q[2]
    sum(other.(y, q))
    sum(other.(y, q[1]))
    sum(of_one.(y, q))
    sum(arms.(y, q))
    sum(arms.(y, q[1])) * q[2]
    sum(logs.(y, q[1] + 1))
    sum(logs.(none, q[1] - 1)) + q[1]
    sum(chosen.(y, q[1]))
    sum(chosen.(X, q[1:2]))
    sum(other.(X, q[1:2]))
    sum(kind.(q, y))
    sum(counted.(q, y))
    sum(typed.(q, y))
    sum(elements.(q, y))
    sum(normal(q[1], 2.0).logpdf.(y))
    sum(rising.(abs(q[1]) + 1, counts))
    sum(rising.(exp.(q), counts))
    sum(X .* q[1])
    sum(X .* q[1:2])
    sum(X .* q')
    sum(X .* q[1:2] .* X)
    sum(abs2.(y .- q))
    sum(y .* q[1]) * q[2]
    sum(few .* q[1] .+ y .* q[2])
    sum(none .* q[1]) + q[2]
    sum((X .* q[1]) * q)
    sum(cumsum(X .* q'; dims = 2) .* X)
    sum(eachrow(X .* q[1])[2])
    begin; s = 0.0; for i in 1:2; s += sum(X .* q[i]); end; s; end
    q[1] > 0 ? sum(X .* q[1]) : sum(y .* q)""", '\n')
# Arrays that a macro or `@eval` has put into the source.
const PUT_IN = [:(sum(twice.(q[1], $y, 1.0))), :(sum(twice.(y[1:1], $(QuoteNode(copy(y))), 1.0)) * q[2]),
    :(sum(twice.(q[1], $(1:3), 1.0))), :(sum(of_one.($(copy(y)), q)))]
const MADE = map(enumerate([LINES; PUT_IN])) do (k, line)
    ex = line isa Expr ? line : Meta.parse(line)
    kernel = eval(:(@kernel $(Symbol(:line_, k))(q::Vector{Float64}) = begin; lp::Float64 = $ex; end))
    (strip(string(line)), kernel, eval(:(q -> $ex)))
end
@kernel of_no_constant(q::Vector{Float64}) = begin; lp::Float64 = sum(twice.(q[1], changing, 1.0)); end
@kernel times_no_constant(q::Vector{Float64}) = begin; lp::Float64 = sum(changing .* q[1]); end
@kernel only_compared(q::Vector{Float64}) = begin; lp::Float64 = sum(changing .> q[1]) * q[2]; end
@kernel two_sizes(q::Vector{Float64}) = begin; lp::Float64 = sum(twice.(y[1:2], y, q[1])) * q[2]; end
@eval @kernel one_and_three(q::Vector{Float64}) = begin; lp::Float64 = sum(twice.(q[1:1], $(copy(y)), 1.0)); end
end

@testset "a constant array under a dot: $line" for (line, kernel, plain) in ConstantArrays.MADE
    ours = prepare(gradient_kernel(kernel; active = :q))
    enzyme = no_enzyme(kernel, nothing; active = :q, want = :lp)
    reused = prepare_nonallocating(gradient_kernel(kernel; active = :q), [0.5, -0.8, 1.5])
    for q in ([0.5, -0.8, 1.5], [-0.3, 0.7, 0.0])
        slope = difference(plain, (q,), 1)
        value, slopes = ours(q)
        @test value ≈ plain(q) rtol = 1e-13
        @test all(reused(q) .≈ (value, slopes))
        theirs = no_enzyme(enzyme, q)
        theirs === nothing ? (@test close_to(slopes, slope; tolerance = 1e-9)) : like_enzyme((slopes,), (theirs[2],), (slope,); known = 1e-9)
    end
end
@testset "a constant array under a dot: no slope from one that can be another array later, or of another size" begin
    @test_throws r"`changing`, an array that is a global variable" gradient_kernel(ConstantArrays.of_no_constant; active = :q)
    @test_throws r"`changing`, an array that is a global variable" gradient_kernel(ConstantArrays.times_no_constant; active = :q)
    # A comparison has no slope, so no size is asked for.
    @test prepare(gradient_kernel(ConstantArrays.only_compared; active = :q))([1.5, 3.0, 0.0]) == (6.0, [0.0, 2.0, 0.0])
    @test_throws DimensionMismatch prepare(gradient_kernel(ConstantArrays.two_sizes; active = :q))([0.5, -0.8, 1.5])
    # Julia repeats the one entry. An array that the gradient flows through has to have the size of the others.
    @test_throws DimensionMismatch prepare(gradient_kernel(ConstantArrays.one_and_three; active = :q))([0.5, -0.8, 1.5])
end
