module CppDottedComparisonTests
# `a .< b .< c` compares entry by entry and joins the comparisons with `.&` (snag
# `jax-and-cpp-sour-45e4ef5c`). Native Julia is the reference.
include("cpp_generator_cases.jl")

const CASES = [
    #                                                                                     exceptions  portable
    (:band,          :(sum(x .* (0.0 .< x .< 3.0))),                                      nothing,    nothing),
    (:arrays,        :(sum(b .* (x .- 1.0 .<= x .< b))),                                  nothing,    nothing),
    (:number_inside, :(sum(b .* (x .< 1.0 .< b))),                                        nothing,    nothing),
    (:four,          :(sum(b .* (0.0 .< x .!= 3.0 .< b .<= 4.5))),                        nothing,    nothing),
    (:numbers,       :(0.0 .< x[1] .< b[1] ? 1.0 : 2.0),                                  nothing,    nothing),
    # The operand of two comparisons is an expression.
    (:computed,      :(sum(x .* (1.0 .< exp.(x) .< 8.0))),                                nothing,    nothing),
    (:computed_twice, :(sum(x .* (0.5 .< exp.(x) .< abs2.(b) .< 30.0))),                  nothing,    nothing),
    (:nested,        :(sum(x .* (0.0 .< ifelse.(0.0 .< x .< 2.5, x, b) .< 3.5))),         nothing,    nothing),
    # In other expressions.
    (:selected,      :(sum(ifelse.(0.0 .< x .< 2.5, x, b))),                              nothing,    nothing),
    (:negated,       :(sum(x .* .!(0.0 .< x .< 2.5))),                                    nothing,    nothing),
    (:counted,       :(1.0 * sum(0.0 .< x .< 2.5)),                                       nothing,    nothing),
    (:condition,     :(all(-1.0 .< x .< 3.5) ? sum(x) : -1.0),                            nothing,    nothing),
    (:stored,        :(b .= x .* (0.0 .< x .< 2.5); b .+= 0.0 .< b .< 2.5; sum(abs2, b)), nothing,    nothing),
    (:generator,     :(sum(sum(b .* (0.0 .< b .< v)) for v in x)),                        nothing,    nothing),
    (:loop,          :(s = 0.0; for i in eachindex(x); s += sum(b .* (x[i] .< exp.(b) .< 30.0)); end; s), nothing, nothing),
    # The function has a chain of its own, which runs within the outer one.
    (:local_function, :(h = v -> sum(1.0 .< exp.(v) .< 60.0); sum(b .* (1.0 .< exp.(x) .< 9.0 .* h(2 .* x)))), nothing, nothing),
    # Plain comparisons in the chain.
    (:plain_first,   :(sum(b .* (0.0 < 1.0 .< x))),                                       nothing,    nothing),
    (:plain_last,    :(sum(b .* (x .< 2.5 < 3.0))),                                       nothing,    nothing),
    # Julia computes each operand once, in its own order; a plain comparison
    # after the last dotted one computes no operand after the first that fails.
    (:order,         :(k = 1.0; s = sum(b .* ((k = 2k; k) .< (k += 3.0; k .+ x) .< (k = 5k; k))); 100s + k), nothing, nothing),
    (:lazy,          :(k = 0.0; s = sum(b .* (x .< 2.5 < (k += 1.0; x[1]) < (k += 10.0; 9.0))); 100s + k),   nothing, nothing),
    # A chain of plain comparisons. Julia computes its first operand before the second from 1.14 on, and after it before.
    (:plain_order,   :(k = 1.0; s = (k = 2k; k) < (k += 3.0; k) < (k = 5k; k) ? 1.0 : 0.0; 100s + k),        nothing, nothing),
    (:plain_store,   :(s = b[1] < (b[1] = 9.0; b[2]) < 10.0 ? 1.0 : 0.0; 100s + b[1]),                       nothing, nothing),
    (:plain_name,    :(k = 1.0; s = k < (k = 9.0; 5.0) < 10.0 ? 1.0 : 0.0; 100s + k),                        nothing, nothing),
    (:plain_middle,  :(k = 2.0; s = 0.0 < k < (k = 50.0; 3.0) < 9.0 ? 1.0 : 0.0; 100s + k),                  nothing, nothing),
    (:plain_lazy,    :(k = 0.0; s = x[1] < (k += 1.0; 0.0) < (k += 10.0; 9.0) ? 1.0 : 0.0; 100s + k),        nothing, nothing),
]
define_cases(CASES)
check_cases(CASES)

@kernel chain(x::Vector{Float64}, lo::Float64, hi::Float64) = begin y = sum(x .* (lo .< x .< hi)) end
@kernel joined(x::Vector{Float64}, lo::Float64, hi::Float64) = begin y = sum(x .* ((lo .< x) .& (x .< hi))) end
@testset "a dotted chain is written as its comparisons joined with .&" begin
    for runtime in (:exceptions, :portable)
        source(k) = cpp_source(k; want = :y, name = :kernel, runtime)
        @test source(chain) == source(joined)
    end
end

end
