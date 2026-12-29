# A chain of comparisons with a dot, `a .< b .< c`, compares entry by entry and computes each
# operand once (snag `jax-and-cpp-sour-45e4ef5c`). Values are Julia's own, slopes are compared
# with central differences. Toy data.

using ReactiveKernels, ReactiveKernelsDerivatives, Test
isdefined(@__MODULE__, :difference) || include("differences.jl")

module DottedChains
using ReactiveKernels
const V = Vector{Float64}
# Its chain runs within the one of `in_a_helper`.
@traceable within(v) = sum(ifelse.(1.0 .< exp.(v) .< 60.0, 1.0, 0.0))
for (name, body) in ((:band, :(sum(abs2.(q) .* (0.0 .< q .< b)))), (:arrays, :(sum(q .* (y .- 1 .<= y .< q)))), (:four, :(sum(abs2.(q) .* (0.0 .< y .!= 1.0 .< q .+ 3 .<= 5.0)))),
        (:computed, :(sum(abs2.(q) .* (1.0 .< exp.(q) .< b)))), (:chosen, :(sum(ifelse.(0.0 .< q .< b, abs2.(q), 3 .* q)))), (:all_of_them, :(all(-9.0 .< q .< b) ? sum(abs2, q) : sum(q))),
        (:nested, :(sum(abs2.(q) .* (0.0 .< ifelse.(0.0 .< q .< b, q, 2 .* q) .< 4.0)))), (:plain_first, :(sum(abs2.(q) .* (0.0 < b .< q)))), (:plain_last, :(sum(abs2.(q) .* (q .< b < 9.0)))),
        (:stored, :(x = copy(q); x .= q .* (0.0 .< q .< b); x .+= 0.0 .< q .< b; sum(abs2, x))),
        (:in_a_loop, :(s = 0.0; for v in y; s += sum(abs2.(q) .* (v .< exp.(q) .< 30.0)); end; s)),
        (:in_a_helper, :(sum(abs2.(q) .* (1.0 .< exp.(q) .< 2.0 .* within(2 .* q))))),
        (:set_in_its_middle, :(k = 1.0; s = sum(q .* (0.0 .< (k += 1.0; k) .< b .+ q)); s * k)))
    @eval @kernel $name(q::V, y::V, b::Float64) = begin; lp::Float64 = $body; end
end
end
@testset "a dotted chain of comparisons: $name" for name in (:band, :arrays, :four, :computed, :chosen, :all_of_them, :nested, :plain_first, :plain_last, :stored, :in_a_loop, :in_a_helper, :set_in_its_middle)
    kernel = getglobal(DottedChains, name)
    for b in (2.0, 3.25)
        args = ([0.5, -1.5, 2.25], [1.0, 4.0, 0.6], b)
        value, slope = prepare(gradient_kernel(kernel; active = :q))(args...)
        @test value ≈ kernel(args...) && close_to(slope, difference((a...) -> kernel(a...), args, 1); tolerance = 1e-8)
    end
end
