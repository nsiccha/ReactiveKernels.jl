# `sum(f, x)` where the gradient flows through what `sum` runs over and that is no array: a tuple,
# a named tuple, a pair, a `zip` or an `enumerate`. Julia calls `f` on each part or step and adds
# from the left. Each form stands against the same text run by Julia, its slopes against
# differences, then against Enzyme's.
module SumsOfParts
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using DifferentiationInterface: AutoEnzyme
using MutatingFunctions
import Enzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")
const V = Vector{Float64}

sin_all(v) = sin.(v)
times((a, b)) = a * b
weighted((k, x)) = k * x^2
deep(((i, a), b)) = i * a * b
three((a, b, c)) = a * b + c
curved((a, b)) = a > 0.2 ? exp(b) : b^2
adds_up(q, x) = sum(maximum, q => x) + sum(minimum, (; a = x, b = q))
added(x, q) = sum(times, zip(x, q))
# Told by the type of what it gets, so a pair has to stay one.
kind(p::Pair) = 3 * sum(p.first)
kind(p::NamedTuple) = 5 * sum(p.first)
kind(p) = 7 * sum(first(p))

const PARTS = [
    :(sum(maximum, (q, x))), :(sum(maximum, q => x)), :(sum(first, (; a = q, b = x))), :(sum(abs2, (q[1], q[2], x[1]))),
    :(sum(sum, (q,))), :(sum(sum(sin_all, (q, x)) .* x)), :(sum(isempty, (q, x)) + q[1]), :(sum(maximum, values(q => x))),
    :(begin; t = (q, x); p = t[1] => q[1]; sum(maximum, t) + p.second * sum(p.first) + last(p); end),
    :(sum((q => x)[2]) + sum((q => x)[1])), :(adds_up(q, x)), :(kind(q => x)), :(kind((first = q, second = x))), :(kind((q, x))),
    # The first term of a sum is an `Int` where it is a small whole number, as `true` here.
    :(sum(identity, (true, q[1], q[2]))),
]
const STEPS = [
    :(sum(times, zip(x, q))), :(sum(last, zip(x, q))), :(sum(weighted, enumerate(q))), :(sum(deep, zip(enumerate(q), x))),
    :(sum(three, zip(x, q, 1:5))), :(added(x, q) + added(q, q)), :(x[1] > 0 ? sum(times, zip(x, q)) : q[1]),
    :(sum(curved, zip(x, q))), :(sum(times, zip(q, q))), :(sum(times, zip(x, sin.(q)))), :(sum(times, zip(x, x)) * q[1]),
    :(sum(times, zip(x, 2 .* q)) * sum(times, zip(q, x))),
]
plain(block) = eval(:((q, x) -> $block))
kernel_of(block) = eval(:(@kernel $(gensym(:summed))(q::V, x::V) = begin; lp::Float64 = $block; end))
theirs(kernel, args...) = Base.invokelatest(ask_enzyme, ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp), args...)
function compare(block, q, x)
    f, kernel = plain(block), kernel_of(block)
    value, slopes = Base.invokelatest(prepare(gradient_kernel(kernel; active = :q, want = :lp)), q, x)
    @test value === Base.invokelatest(f, q, x)
    true_ones = Base.invokelatest(difference, f, (q, x), 1)
    @test close_to(slopes, true_ones; tolerance = 1e-7)
    # Registered Enzyme refuses most of these kernels.
    enzyme = theirs(kernel, q, x)
    enzyme === nothing || like_enzyme((slopes,), (last(enzyme),), (true_ones,); known = 1e-7)
end

@testset "over parts: $block" for block in PARTS
    compare(block, [0.3, 0.8], [0.5, 0.1])
end
# As many passes as the shortest has entries.
@testset "over steps: $block" for block in STEPS
    compare(block, [0.3, 0.8], [0.5, 0.1])
    compare(block, [0.3, 0.8, -0.4], [0.5, 0.1])
    compare(block, [0.3], [0.5])
end

@kernel of_32_bits(q::Vector{Float32}, x::Vector{Float32}) = begin
    lp::Float32 = sum(times, zip(x, q))
end
@kernel of_both(q::V, x::Vector{Float32}) = begin
    lp::Float64 = sum(times, zip(x, q))
end
@kernel over_a_zip(q::V, x::V) = begin
    lp::Float64 = sum(times, zip(x, q))
end
@testset "the types and the ends of a sum over steps" begin
    q, x = Float32[0.3, 0.8], Float32[0.5, 0.1]
    value, slopes = prepare(gradient_kernel(of_32_bits; active = :q, want = :lp))(q, x)
    @test value === of_32_bits(q, x)
    @test slopes == x && slopes isa Vector{Float32}
    value, slopes = prepare(gradient_kernel(of_both; active = :q, want = :lp))([0.3, 0.8], x)
    @test value === of_both([0.3, 0.8], x)
    @test slopes == Float64.(x)
    # Julia has no sum of no steps, and says so too.
    g = prepare(gradient_kernel(over_a_zip; active = :q, want = :lp))
    @test_throws "reducing over an empty collection" over_a_zip(Float64[], [0.5, 0.1])
    @test_throws "reducing over an empty collection" g(Float64[], [0.5, 0.1])
    # The sign of a zero: from `0.0` the sum would be `0.0`.
    @test prepare(gradient_kernel(over_a_zip; active = :q, want = :lp))([-0.0], [1.0])[1] === -0.0
    # A loop runs, however long the arrays are: one pass is written, and a call allocates the slopes alone.
    long = rand(1000)
    g(long, long)
    @test g(long, long)[2] == long
end

# Not known without a value: which type `f` gives, or what a function of the author's does.
halves((a, b)) = (a, b)
const Named = @NamedTuple{first::V, second::V}
@testset "a sum over steps that is refused" begin
    refused(block, words) = @test_throws words gradient_kernel(kernel_of(block); active = :q, want = :lp)
    refused(:(first(sum(halves, zip(x, q)))), "whose terms are no numbers of one type")
    # A pair is no named tuple with the names `first` and `second`. Julia throws here.
    refused(:(begin; p::Named = q => x; sum(p.first); end), "a Pair{Vector{Float64}, Vector{Float64}} as a @NamedTuple")
    refused(:(sum(((q => x)::Named).first)), "is a Pair{Vector{Float64}, Vector{Float64}}")
    refused(:(sum(p -> p[1] * p[2], zip(x, q))), "a function written in place")
end
end
