# Dots and sums over what is no array: a `zip`, an `enumerate`, `pairs`, a tuple, a `Ref`. Toy data.
# A dot without an array is written as a plain call, so it is taken only where Julia's dots take
# each operand as one value. Values are compared with Julia's own, slopes with central differences
# and with Enzyme.

using ReactiveKernels, ReactiveKernelsDerivatives, Test
import Enzyme
using DifferentiationInterface: AutoEnzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")

module RunOver
using ReactiveKernels
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
const V, Z = Vector{Float64}, typeof(zip([0.0], [0.0]))
struct Scale
    by::Float64
end
Base.broadcastable(a::Scale) = Ref(a)
scaled(a, x) = a.by * x^2
applied(f, x) = f(x)
larger((a, b)) = max(a, b)
for (name, c) in ((:largest_of_pairs, :(sum(maximum, zip(w, x)))), (:smallest_of_pairs, :(sum(minimum, zip(w, x)))), (:first_of_pairs, :(sum(first, zip(w, x)))),
        (:lengths_of_pairs, :(sum(length, zip(w, x)))), (:larger_ones, :(sum(larger, zip(w, x)))), (:of_an_input, :(sum(larger, z))), (:largest_of_input, :(sum(maximum, z))),
        (:counted, :(sum(first, enumerate(x)))), (:largest_of_count, :(sum(maximum, enumerate(x)))), (:by_index, :(sum(first, pairs(x)))),
        (:of_a_tuple, :(sum(abs2, (w[1], x[1])))), (:over_arrays, :(sum(max.(w, x)))),
        (:dotted_pairs, :(sum(maximum.(zip(w, x))))), (:dotted_input, :(sum(maximum.(z)))), (:dotted_count, :(sum(maximum.(enumerate(x))))), (:in_a_ref, :(sum(length.(Ref(w))))))
    @eval @kernel $name(q::V, w::V, x::V, z::Z) = begin; lp::Float64 = $c * q[1] + sum(abs2, q); end
    # On a line of its own, which is of data alone.
    @eval @kernel $(Symbol(name, :_alone))(q::V, w::V, x::V, z::Z) = begin; c = $c; lp::Float64 = c * q[1] + sum(abs2, q); end
end
@kernel dotted_law(q::V, w::V, x::V, z::Z) = begin; lp::Float64 = sum(normal(q[1], 1.0).logpdf.(z)); end
# Dots without an array that Julia takes as one call.
@kernel one_value_each(q::V, a::Scale, y::Float64) = begin
    lp::Float64 = scaled.(a, q[1]) + applied.(sin, q[2]) * exp.(y) + normal(q[1], 1.0).logpdf.(y)
end
@kernel sums_of_rows(q::V, X::Matrix{Float64}) = begin
    lp = sum(sum.(eachrow(X)) .* q)
end
@kernel sums_of_moving_rows(q::V, X::Matrix{Float64}) = begin
    A = X .* q[1]
    lp = sum(sum.(eachrow(A))) * q[2]
end
end
@testset "a sum over what is no array adds up what Julia runs over: $name" for (name, c) in (:first_of_pairs => 1.1, :larger_ones => 1.3,
        :lengths_of_pairs => 4, :of_an_input => 1.3, :counted => 3, :by_index => 3, :of_a_tuple => 0.34, :over_arrays => 1.3)
    q, w, x = [0.3, 0.8], [0.3, 0.8], [0.5, 0.1]
    args = (q, w, x, zip(w, x))
    for kernel in (getglobal(RunOver, name), getglobal(RunOver, Symbol(name, :_alone)))
        value, slope = prepare(gradient_kernel(kernel; active = :q))(args...)
        @test value ≈ kernel(args...) ≈ c * 0.3 + 0.73 && close_to(slope, difference((a...) -> kernel(a...), args, 1); tolerance = 1e-9)
        like_enzyme((slope,), (ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(args...)[2],), ([c + 0.6, 1.6],))
    end
end
# Not every version of Julia works out the type of these sums. They were the largest or the least of all.
@testset "a sum over what is no array is right or refused: $name" for (name, c) in (:largest_of_pairs => 1.3, :smallest_of_pairs => 0.4, :largest_of_input => 1.3, :largest_of_count => 3.0)
    q, w, x = [0.3, 0.8], [0.3, 0.8], [0.5, 0.1]
    for kernel in (getglobal(RunOver, name), getglobal(RunOver, Symbol(name, :_alone)))
        g = try
            gradient_kernel(kernel; active = :q)
        catch e
            e isa GradientError && occursin("does not follow from its", sprint(showerror, e)) || rethrow()
            nothing
        end
        @test g === nothing || all(map(≈, prepare(g)(q, w, x, zip(w, x)), (c * 0.3 + 0.73, [c + 0.6, 1.6])))
    end
end
# Julia runs over these and the plain call does not, so the gradient would be that of another kernel.
# A wrong gradient is worse than a refusal.
@testset "a dot over what is no array is not written as a plain call: $name" for (name, what) in (:dotted_pairs => "Zip", :dotted_input => "Zip", :dotted_count => "Enumerate",
        :in_a_ref => "RefValue", :dotted_law => "Zip")
    @test_throws "runs over what is in a `$what`, which is no array" gradient_kernel(getglobal(RunOver, name); active = :q)
end
@testset "a line of data alone with such a dot stays as Julia runs it: $name" for (name, c) in (:dotted_pairs_alone => 1.3, :dotted_input_alone => 1.3, :dotted_count_alone => 3.0, :in_a_ref_alone => 2)
    q, w, x = [0.3, 0.8], [0.3, 0.8], [0.5, 0.1]
    value, slope = prepare(gradient_kernel(getglobal(RunOver, name); active = :q))(q, w, x, zip(w, x))
    @test value ≈ c * 0.3 + 0.73 && slope ≈ [c + 0.6, 1.6]
end
# Empty keywords have `Union{}` in their type, which is below every other type and has no value.
@testset "a call without keywords is not taken for one that hands on an unknown function" begin
    D = ReactiveKernelsDerivatives
    none, some = typeof(pairs(NamedTuple())), typeof(pairs((; f = Function[sin])))
    @test !D.may_be_unknown(none) && !D.calls_the_rest(none) && D.may_be_unknown(some)
    q, X = [0.3, 0.8], [1.0 2.0 3.0; 4.0 5.0 6.0]
    value, slope = prepare(gradient_kernel(RunOver.sums_of_rows; active = :q))(q, X)
    @test value ≈ 6 * 0.3 + 15 * 0.8 && slope ≈ [6.0, 15.0]
    @test_throws "`sum.` of all columns or rows of a matrix that the gradient flows through" gradient_kernel(RunOver.sums_of_moving_rows; active = :q)
end
@testset "a dot over single values is one call" begin
    args = ([0.3, 0.8], RunOver.Scale(2.0), 0.4)
    value, slope = prepare(gradient_kernel(RunOver.one_value_each; active = :q))(args...)
    @test value ≈ 2 * 0.3^2 + sin(0.8) * exp(0.4) - 0.1^2 / 2 - log(2pi) / 2
    @test slope ≈ [4 * 0.3 + 0.1, cos(0.8) * exp(0.4)]
end
