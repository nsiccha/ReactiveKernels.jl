module JAXDottedComparisonTests

# `a .< b .< c` in `jax_source` compares entry by entry and joins the comparisons with
# `.&` (snag `jax-and-cpp-sour-45e4ef5c`), in the functions and in `prepare_data`.
# Native Julia is the reference, also for gradients.

using ReactiveKernels
using Test

include("jax_python.jl")

const V, M, F = Vector{Float64}, Matrix{Float64}, Float64
const Rows = Vector{Vector{Float64}}

@traceable in_a_helper(x, lo, hi) = sum(abs2, x[1] .* (lo .< x .< hi)) + sum(x)
@traceable function in_a_loop(x, w)
    s = 0.0
    for i in eachindex(w)
        s += sum(abs2.(x) .* (w[i] .< exp.(x) .< 30.0))
    end
    s
end
@traceable function in_stores(x)
    y = zeros(length(x))
    y .= x .* (0.0 .< x .< 2.0)
    y .+= 0.0 .< x .< 2.5
    y
end
# Julia computes each operand once, in its own order.
@traceable function in_order(x)
    k = 1.0
    s = sum(x .* ((k = 2k; k) .< (k += 3.0; k .+ x) .< (k = 5k; k)))
    100s + k
end

# The function has a chain of its own, which runs within the outer one.
@traceable function around_a_function(x)
    h = v -> sum(1.0 .< exp.(v) .< 60.0)
    sum(abs2.(x) .* (1.0 .< exp.(x) .< 2.0 .* h(2 .* x)))
end

@kernel band(x::V, b::F) = begin y = sum(abs2.(x) .* (0.0 .< x .< b)) end
@kernel joined(x::V, b::F) = begin y = sum(abs2.(x) .* ((0.0 .< x) .& (x .< b))) end
@kernel arrays(x::V, w::V) = begin y = sum(x .* (w .- 1 .<= w .< x)) end
@kernel number_inside(x::V, w::V) = begin y = sum(abs2.(x) .* (w .< 2.0 .< w .+ 2)) end
@kernel four(x::V, w::V) = begin y = sum(abs2.(x) .* (0.0 .< w .!= 1.0 .< x .+ 3 .<= 5.0)) end
@kernel numbers(a::F, b::F) = begin y = (0.0 .< a .< b) ? 2a : 3a end
@kernel computed(x::V, b::F) = begin y = sum(abs2.(x) .* (1.0 .< exp.(x) .< b)) end
@kernel nested(x::V, b::F) = begin y = sum(abs2.(x) .* (0.0 .< ifelse.(0.0 .< x .< b, x, 2 .* x) .< 4.0)) end
@kernel selected(x::V, b::F) = begin y = sum(ifelse.(0.0 .< x .< b, abs2.(x), 3 .* x)) end
@kernel negated(x::V, b::F) = begin y = sum(abs2.(x) .* .!(0.0 .< x .< b)) end
@kernel condition(x::V, b::F) = begin y = all(-9.0 .< x .< b) ? sum(abs2, x) : sum(x) end
@kernel dot_macro(x::V, b::F) = begin y = sum(@. x^2 * (0.0 < x < b)) end
@kernel matrix(x::V, w::V) = begin y = sum(abs2.(x) .* (x .< w' .< 4.0)) end
@kernel helper(x::V, b::F) = begin y = in_a_helper(x, 0.0, b) end
@kernel loop(x::V, w::V) = begin y = in_a_loop(x, w) end
@kernel stores(x::V) = begin y = sum(abs2, in_stores(x)) end
@kernel order(x::V) = begin y = in_order(x) end
@kernel local_function(x::V) = begin y = around_a_function(x) end
@kernel plain_first(x::V, b::F) = begin y = sum(abs2.(x) .* (0.0 < b .< x)) end
@kernel plain_last(x::V, b::F) = begin y = sum(abs2.(x) .* (x .< b < 9.0)) end
# The slope of `log` is infinite where the chain is false.
@kernel guarded(x::V, b::F) = begin y = sum((0.0 .< x .< b) .* log.(x)) end
@kernel cells(x::V, w::V) = begin
    y = sum(plate(x) do xi
        sum(abs2, xi .* (0.0 .< w .< 2.0))
    end)
end
@kernel rows(a::F, r::Rows) = begin
    y = a * sum(plate(r) do row
        sum(row .* (0.5 .< row .< 2.5))
    end)
end
@kernel scaled(a::F, x::V, b::F) = begin y = sum(a .* x .* (0.0 .< x .< b)) end
# `keep` and `n` are computed in `prepare_data`.
@kernel prepared(a::F, w::V, i::Vector{Int}) = begin
    keep = 0.0 .< exp.(w) .< 20.0
    n = sum(1 .< i .<= 3)
    y = a * n * sum(w[keep])
end

case(name, kernel, have, args...; data = (), grad = true) = (; name, kernel, args, have, data, want = :y, grad)
const X, W = [0.5, -1.5, 2.25], [1.0, 4.0, 0.5]

@testset "jax_source: a dotted chain of comparisons" begin
    @test replace(string(jax_source(band; want = :y)), "band" => "joined") == string(jax_source(joined; want = :y))
    rk_jax_test_cases([
        case("band", band, (:x, :b), X, 2.0),
        case("nothing holds", band, (:x, :b), X, 0.1),
        case("empty", band, (:x, :b), Float64[], 2.0; grad = false),
        case("arrays", arrays, (:x, :w), X, W),
        case("arrays of other lengths", arrays, (:x, :w), X, [1.0, 2.0]),
        case("a number in the middle", number_inside, (:x, :w), X, W),
        case("four operands", four, (:x, :w), X, W),
        case("numbers", numbers, (:a, :b), 0.75, 2.0),
        case("numbers, false", numbers, (:a, :b), 2.75, 2.0),
        case("computed", computed, (:x, :b), X, 5.0),
        case("nested", nested, (:x, :b), X, 2.0),
        case("ifelse", selected, (:x, :b), X, 2.0),
        case("negated", negated, (:x, :b), X, 2.0),
        case("condition", condition, (:x, :b), X, 3.0),
        case("condition, false", condition, (:x, :b), X, 2.0),
        case("@.", dot_macro, (:x, :b), X, 2.0),
        case("matrix", matrix, (:x, :w), X, [1.0, 4.0, 0.75]),
        case("helper", helper, (:x, :b), X, 2.0),
        case("loop", loop, (:x, :w), X, W),
        case("stores", stores, (:x,), X),
        case("order", order, (:x,), X),
        case("local function", local_function, (:x,), X),
        case("plain comparison first", plain_first, (:x, :b), X, 2.0),
        case("plain comparison last", plain_last, (:x, :b), X, 2.0),
        case("guarded slope", guarded, (:x, :b), [0.5, 0.0, 2.25], 2.0; grad = [2.0, 0.0, 0.0]),
        case("cells", cells, (:x, :w), X, W),
        case("ragged rows", rows, (:a, :r), 0.75, [[1.0], [2.0, 3.0], Float64[]]),
        case("ragged data", rows, (:a, :r), 0.75, [[1.0], [2.0, 3.0], Float64[]]; data = (:r,)),
        case("data", scaled, (:a, :x, :b), 0.75, X, 2.0; data = (:x, :b)),
        case("prepared", prepared, (:a, :w, :i), 0.75, W, [1, 2, 3, 4]; data = (:w, :i)),
    ])
end

end
