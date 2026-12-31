# What the reverse leaves out: a quotient that is multiplied back, a second total,
# the side of an `ifelse` that is not chosen, a second run of a branch.

using ReactiveKernels, ReactiveKernelsDerivatives, ReactiveKernelsJS, Test
import ReactiveKernelsWGSL
import ReactiveKernelsCpp, ReactiveKernelsJAX   # `cpp_source` and `jax_source` are their methods since the back ends are packages
using DifferentiationInterface: AutoEnzyme
import Enzyme, MutatingFunctions
using LinearAlgebra: Diagonal, LowerTriangular, dot
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
isdefined(@__MODULE__, :difference) || include("differences.jl")

module Shorter
using ReactiveKernels
using ReactiveKernels: _rk_logrising as logrising
using LogExpFunctions: logaddexp, logistic
using LinearAlgebra: I, LowerTriangular, Symmetric
const V = Vector{Float64}
@kernel scaled(q::V, y::V) = begin
    z = (y .- q[1]) ./ exp(q[2])
    lp = -sum(abs2, z) / 2 - length(y) * q[2]
end
@kernel two_entries(q::V, y::V) = begin
    lp = -sum(abs2, y .- q[1]) / 2 - q[2]^2
end
# Plates that become one loop, whose cells add to a slope at the row's own position.
@kernel own_entries(q::V, y::V) = begin
    lp::Float64 = sum(plate(q, y) do qi, yi; yi > 0 ? log(yi) * qi : qi^2 * yi; end)
end
@kernel one_array(q::V, y::V) = begin
    lp::Float64 = sum(plate(q) do qi; qi > 0 ? log(qi) : qi^2; end) * y[1]
end
# The loop computes the mean of each row itself, and writes nothing.
@kernel mean_of_a_row(q::V, y::V) = begin
    mean = q[1] .+ q[2] .* y
    lp::Float64 = sum(plate(y, mean) do yi, m; yi > 0 ? log(yi) * m : m^2 * yi; end) * q[3]
end
# The same of single numbers, for JAX: it refuses a gradient that adds to several single entries of one vector.
@kernel mean_of_numbers(a::Float64, b::Float64, s::Float64, y::V) = begin
    mean = a .+ b .* y
    lp::Float64 = sum(plate(y, mean) do yi, m; yi > 0 ? log(yi) * m : m^2 * yi; end) * s
end
@kernel one_size(q::V, y::V) = begin
    lp = -sum(abs2, y .- q) / 2
end
@kernel in_an_arm(q::V, y::V) = begin
    lp = if q[1] > 0
        -sum(abs2, y .- q[2]) / 2
    else
        -q[1]^2
    end
end
@kernel dotted_exp(q::V, y::V) = begin
    lp = sum(y .* q[1] .- exp.(q[2] .* y))
end
@kernel log_of_quotient(q::V) = begin
    lp::Float64 = sum(log.(1 ./ (1 .+ exp.(-q))))
end
@kernel weighted_quotients(q::V, y::V, w::V) = begin
    lp::Float64 = sum(w .* (y ./ exp.(q)))
end
@kernel weighted_numbers(q::V, y::V, w::V) = begin
    lp::Float64 = w[1] * (y[1] / exp(q[1])) + w[2] * (y[2] / exp(q[2])) + w[3] * (y[3] / (w[2] * exp(q[3])))
end
@kernel log1p_of_quotient(q::V) = begin
    lp::Float64 = sum(log1p.(-(1 ./ (1 .+ exp.(-q)))))
end
# A step in between is 0 or infinite where the slope is a plain number.
@kernel log_of_three_logistic(q::V) = begin
    lp::Float64 = sum(log.(3 .* logistic.(q)))
end
@kernel log_of_logistics(w::Float64, q::V, y::V) = begin
    lp::Float64 = sum(log.(logistic.(q) .* 3) .+ log.(logistic.(q) ./ 3) .- log.(w .* logistic.(.-q)) .+ log.(logistic.(q) ./ y))
end
@kernel log_of_logistic32(q::Vector{Float32}) = begin
    lp::Float32 = sum(log.(3 .* logistic.(q)))
end
@kernel log_of_weight(w::V, q::V) = begin
    lp::Float64 = sum(log.(w ./ exp.(q)))
end
@kernel log_of_one_weight(w::Float64, q::V) = begin
    lp::Float64 = sum(log.(w ./ (3 .* exp.(q))))
end
@kernel log_of_quotients(w::Float64, y::V, a::V) = begin
    lp::Float64 = sum(a .* log.(w ./ y))
end
@kernel log_of_quotients_by_entry(w::V, y::V, a::V) = begin
    lp::Float64 = sum(a .* log.(w ./ y))
end
@kernel log_of_quotients_in_cells(w::Float64, y::V, a::V) = begin
    lp::Float64 = sum(plate(y, a) do yi, ai; ai * log(w / yi); end)
end
@kernel log_of_quotient_columns(w::V, y::Matrix{Float64}, a::Matrix{Float64}) = begin
    lp::Float64 = sum(a .* log.(w ./ y))
end
@kernel whole_and_short(k::Vector{Int64}, x::Vector{Float32}) = begin
    lp = sum(plate(k, x) do ki, xi; log(exp(ki) + exp(xi)); end)
end
@kernel log_of_exponentials(w::Float64, q::V, a::V) = begin
    lp::Float64 = sum(a .* log.(w ./ exp.(q)))
end
@kernel log_of_numbers(w::Float64, q::Float64) = begin
    lp::Float64 = log(w / exp(q)) + 2 * log(3 * logistic(q))
end
# Its value is 0 there, and so is its slope.
@kernel root_of_weight(w::V, q::V) = begin
    lp::Float64 = sum(sqrt.(w ./ exp.(q)))
end
# Only a part of the inverse is read.
@kernel log_of_column(q::V, W::Matrix{Float64}) = begin
    A = inv.(W .* q)
    lp::Float64 = sum(log.(A[:, 1]))
end
@kernel log_of_column32(q::Vector{Float32}, W::Matrix{Float32}) = begin
    A = inv.(W .* q)
    lp::Float32 = sum(log.(A[:, 1]))
end
# `v' * y` is a number written with `*`, and `y` is no factor of it.
@kernel over_dot(q::V, y::V, v::V) = begin
    w = y .* q
    s = v' * y
    lp::Float64 = sum(w ./ s)
end
@kernel over_own_dot(q::V, y::V) = begin
    s = y' * q
    lp::Float64 = sum((y .* q) ./ s) + sum(y ./ s) + 1 / s
end
# What is left after `u` cancels has the size of a row, or of a column.
@kernel over_table(q::Matrix{Float64}, u::V, v::V) = begin
    lp::Float64 = sum((u .* q) ./ (u .* v')) + sum((q .* v') ./ (u .* v'))
end
@kernel over_table_of_one(q::V, u::V, v::V) = begin
    lp::Float64 = sum((u .* q) ./ (u .* v'))
end
@kernel sum_of_quotients(q::V, y::V) = begin
    lp = sum((y .- q[1]) ./ exp(q[2]))
end
@kernel weighted(q::V, y::V, w::Float64) = begin
    lp = sum((y .- q[1]) .* w)
end
@kernel weighted_twice(q::V, y::V, x::V, w::Float64) = begin
    lp = sum((y .- q[1] .* x) .* w)
end
# The scale cancels, and what is left is a product with `w`.
@kernel scale_cancels(q::V, y::V, u::V, w::Float64) = begin
    s = exp(q[2])
    m = q[1] * s
    lp = sum(((y .- m) ./ s) .* u .* w)
end
@kernel mean_distance(q::V, y::V) = begin
    lp = sum(y .- q[1]) / length(y)
end
@kernel mean_of_two(q::V, y::V, flag::Bool) = begin
    m = ifelse(flag, q[1], q[2])
    lp = sum(y .- m) / length(y)
end
@kernel sum_beside_mean(q::V, y::V, a::V) = begin
    lp = sum(a) * (sum(y .- q[1]) / length(y))
end
# The derivative of `logrising` comes from a rule of ReactiveKernels.
@kernel weighted_rule(q::V, k::Vector{Int}, w::Float64) = begin
    lp = w * sum(logrising.(q[1], k))
end
@kernel weights32(q::V, w::Vector{Float32}) = begin
    lp = sum(ifelse.(q .> 0, q, 2 .* q) .* w)
end
@kernel two_types(q::V, p::Vector{Float32}, w::Vector{Float32}, z::V) = begin
    lp = sum(ifelse.(z .> 0, q .* w, q .* z))
end
# Data of 32 bits beside parameters of 64. The kernel computes each of these with the
# 64 bits of `q`, and the way back meets two values of the data.
const W, W2 = Vector{Float32}, Matrix{Float32}
const BY_DATA = Dict{Symbol,KernelSpec}(name => KernelSpec(
    :($name(q::V, w::W, v::W, X::W2) = begin lp::Float64 = $body end); mod = @__MODULE__)
    for (name, body) in (
        :product => :(sum(w .* (v .* q))),
        :square => :(sum(w .* (w .* q))),
        :quotient => :(sum(w .* (q ./ v))),
        :below => :(sum(w .* (q[1] .* v ./ q[2]))),
        :added => :(sum(w .* q) + sum(v .* q)),
        :taken_off => :(sum(w .* q) - sum(v .* q)),
        :summed => :(sum(w .* q[1]) + sum(v .* q[2])),
        :whole_number => :(sum(w .* (3 .* q))),
        :matrix => :(sum(w .* (X * q))),
        :matrix_and_product => :(sum(w .* (X * (v .* q)))),
        :row => :(sum(w .* (q .* v'))),
        :rows => :(sum(X .* (q .+ v'))),
        :columns => :(sum(X .* (v .+ q'))),
        :table => :(sum(w .* atan.(q, v))),
        :exponent => :(sum(v .^ q)),
        :solve => :(sum(w .* (LowerTriangular(X) \ q))),
        :shift => :(sum(X .* (zeros(2, 2) + q[1] * I))),
        :unit => :(sum(X .* Matrix(q[1] * I, 2, 2))),
        :folded => :(sum(X .* Symmetric(q * q'))),
        :own_squares => :(sum(w .* (w .* q[1])) + q[2] * sum(w .^ 2)),
        :numbers => :(w[1] * (v[1] * q[1]) + w[2] * (q[2] / v[2])),
        :loop => :(begin total = 0.0; for i in eachindex(w); total += w[i] * (v[i] * q[i]); end; total end),
        :loop_below => :(begin total = 0.0; for i in eachindex(w); total += w[i] * (q[1] * v[i] / q[2]); end; total end)))
# `loggamma` stands for any function that a loop calls entry by entry.
@noinline called(x) = x < 0 ? -x : log(x + 1)
@kernel counts(q::V, k) = begin
    lp = sum(k .* q .- exp.(q) .- called.(k .+ 1.0))
end
@kernel same_entry(q::V) = begin
    lp = q[1] * 2 + q[end]^2 + sum(q[1:1]) * 3
end
# `view` and `getindex` are two calls that read the same entries.
@kernel by_group(q::V, group::Vector{Int}, k) = begin
    lp = sum(q[group] .* k) + sum(view(q, group) .^ 2) + sum(q[group])
end
@kernel one_side(x::V, y::V) = begin
    lp = sum(ifelse.(x .> 0, sqrt.(x) .* y, 3 .* x)) + sum(ifelse.(y .> 0, x, 0.0))
end
@kernel huber(q::V, y::V) = begin
    r = y .- q[1]
    lp = -sum(ifelse.(abs.(r) .< 1, r .^ 2 ./ 2, abs.(r) .- 0.5))
end
# --- branches
@kernel entries(q::V, flag::Bool) = begin
    lp = 3 * (flag ? tanh(q[1]) * q[2] : q[2]^2)
end
@kernel later_factor(q::V, y::V, flag::Bool) = begin
    s = flag ? sum(tanh.(q .* y)) : sum(q)
    lp = s * exp(s / 10) + q[1]
end
# In `s`, only the size of `w` is known to be that of `q`, and `w` comes later.
@kernel size_known_later(q::V, y::V, flag::Bool) = begin
    s = flag ? sum(q[1] .* y) + sum(q .+ 1) : 0.0
    w = exp.(y)
    lp = s + sum(w .* q) + sum(q .+ s)
end
@kernel gives_an_array(q::V, y::V, flag::Bool) = begin
    a = flag ? tanh.(q) : q .* y
    lp = sum(a .* a .* y)
end
@kernel in_each_other(q::V, y::V, flag::Bool, other::Bool) = begin
    s = flag ? (other ? sum(tanh.(q)) * q[1] : q[2]) : (other ? q[1] : sum(q .* y))
    lp = s^2 + s
end
@kernel array_of_branches(q::V, y::V, flag::Bool, other::Bool) = begin
    a = flag ? q .* (other ? q[1] : sum(tanh.(q))) : q .+ y
    lp = sum(a .^ 2 .* y)
end
@kernel counts_in_a_branch(q::V, k, flag::Bool) = begin
    lp = flag ? sum(k .* (k .* q)) : q[1] * k[1] * k[1]
end
@kernel different_sizes(q::V, y::V, flag::Bool) = begin
    lp = flag ? sum(q .* y) : q[1]
end
# Only one arm reads the entry, and it may not be there when the other one runs.
@kernel third_or_first(q::V, third::Bool) = begin
    lp = third ? q[3] * 2 : q[1] * q[1]
end
@kernel one_or_none(q::V, k::Int, flag::Bool) = begin
    lp = flag ? q[k]^2 : 0.5 * length(q)
end
@kernel one_of_a_matrix(q::Matrix{Float64}, flag::Bool) = begin
    lp = 3 * (flag ? q[2, 1]^2 : 1.0)
end
@kernel read_by_both(q::V, flag::Bool) = begin
    lp = exp(q[1]) * (flag ? q[2] * q[1] : q[1] + tanh(q[2]))
end
# What is multiplied in after the branch can be infinite.
@kernel weighted_arm(q::V, y::V, w::Float64, flag::Bool) = begin
    s = flag ? sum(tanh.(q)) : sum(y)
    lp = w * s
end
@kernel weighted_rows(q::V, y::V, w::Float64, flag::Bool) = begin
    s = flag ? sum(q[1] .* y) : 0.0
    lp = -(w * s)
end
@kernel weighted_group(q::V, group::Vector{Int}, w::Float64, flag::Bool) = begin
    s = flag ? sum(q[group]) : sum(ifelse.(q .> 0, 2 .* q, 1.0))
    lp = w * s
end
# The cells of a plate are written as elementwise steps, each beside the same dotted.
@kernel softplus_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        eta = q[1] + q[2] * yi
        yi * eta - log1p(exp(eta))
    end
    lp::Float64 = sum(cells)
end
@kernel softplus_dotted(q::V, y::V) = begin
    eta = q[1] .+ q[2] .* y
    lp::Float64 = sum(y .* eta .- log1p.(exp.(eta)))
end
@kernel mixture_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        logaddexp(-(yi - q[1])^2 / 2, -(yi - q[2])^2 / 2)
    end
    lp::Float64 = sum(cells)
end
@kernel mixture_dotted(q::V, y::V) = begin
    lp::Float64 = sum(logaddexp.(.-(y .- q[1]) .^ 2 ./ 2, .-(y .- q[2]) .^ 2 ./ 2))
end
@kernel count_cells(q::V, k::Vector{Int}) = begin
    cells = plate(k) do ki
        ki * q[1] - called(ki + 1.0)
    end
    lp::Float64 = sum(cells) + q[2]
end
@kernel count_dotted(q::V, k::Vector{Int}) = begin
    lp::Float64 = sum(k .* q[1] .- called.(k .+ 1.0)) + q[2]
end
# `log(q[1])` runs once for all cells, in a branch, as it may throw.
@kernel weighted_cells(q::V, y::V, w::Float64) = begin
    cells = plate(y) do yi
        yi * log(q[1])
    end
    lp::Float64 = w * sum(cells)
end
@kernel same_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        q[1]^2
    end
    lp::Float64 = sum(cells .* cells .+ y .* cells)
end
# The arrays made in an arm are read once each.
@kernel scaled_in_arm(q::V, y::V, flag::Bool) = begin
    s = flag ? sum(((y .- q[1]) ./ exp(q[2])) .^ 2) : q[1]
    lp = -s / 2 - q[2]
end
@kernel rates_in_arm(q::V, y::V, x::V, flag::Bool) = begin
    s = flag ? sum(exp.(q[1] .+ q[2] .* x) .* y) : sum(y .* q[1])
    lp = -2.5 * s
end
@kernel rates_twice(q::V, y::V, x::V) = begin
    eta = q[1] .+ q[2] .* x
    lp = sum(exp.(.-eta) .* y .- eta) - sum(exp.(.-(x .- q[1]) .^ 2 ./ 2))
end
# What the rows are multiplied by has an infinite slope at some `q[2]`.
@kernel by_quotient(q::V, y::V) = begin
    lp = sum((y .- q[1]) .* (1 / q[2]))
end
@kernel by_two(q::V, y::V) = begin
    w = q[1] / q[2]
    lp = sum((y .- q[1]) .* w)
end
@kernel by_logarithm(q::V, y::V) = begin
    lp = -sum(y .* log(q[2])) / 2
end
@kernel by_chain(q::V, y::V) = begin
    w = exp(1 / q[2])
    lp = sum((y .- q[1]) .* w)
end
@kernel by_inverse(q::V, y::V) = begin
    lp = sum((y .- q[1]) .* inv(q[2]))
end
@kernel by_root(q::V, y::V) = begin
    lp = sum((y .- q[1]) .* sqrt(q[2]))
end
@kernel by_power(q::V, y::V) = begin
    lp = sum((y .- q[1]) .* q[2]^-2)
end
@kernel by_exponential(q::V, y::V) = begin
    lp = sum((y .- q[1]) .* exp(q[2]))
end
@kernel by_factor(q::V, y::V) = begin
    lp = y[1] * (1 / q[2])
end
# The same outside the sum: the density itself is `0 * Inf`, `0 / 0` or `0 * 0`.
@kernel outside_product(q::V, y::V) = begin
    lp = sum(y .- q[1]) * (1 / q[2])
end
@kernel outside_quotient(q::V, y::V) = begin
    lp = sum(y .- q[1]) / q[2]
end
@kernel outside_power(q::V, y::V) = begin
    lp = sum(y .- q[1]) * q[2]^0.5
end
@kernel straight_line(q::V, x, y) = begin
    lp::Float64 = -sum(abs2, y .- q[1] .- q[2] .* x) / 2
end
@kernel one_arm_throws(q::V, flag::Bool) = begin
    lp = 2 * (flag ? q[2]^2 : throw(ArgumentError("not this one")))
end
@kernel pair_of_numbers(q::V, y::V) = begin
    lp = logaddexp(q[1], q[2]) + sum(y .* q[1])
end
@kernel line(q::V, X::Matrix{Float64}, y::V) = begin
    lp = -sum(abs2, y .- X * q) / 2
end
@kernel line32(q::Vector{Float32}, X::Matrix{Float32}, y::Vector{Float32}) = begin
    lp = -sum(abs2, y .- X * q) / 2
end
@kernel line_mixed(q::V, X::Matrix{Float32}, y::V) = begin
    lp = -sum(abs2, y .- X * q) / 2
end
@kernel line_whole(q::V, X::Matrix{Int}, y::V) = begin
    lp = -sum(abs2, y .- X * q) / 2
end
@kernel two_results(q::V, y::V, flag::Bool) = begin
    lp = begin
        if flag
            a = q[1] * q[1]
            b = sum(tanh.(q .* y))
        else
            a = q[2]
            b = a * 3
        end
        a * b + a
    end
end
end
module ShorterFixed
using ReactiveKernels
const V = Vector{Float64}
@kernel scale(q::V, x, y) = begin
    lp::Float64 = -sum(abs2, (y .- q[1] .- q[2] .* x) ./ 0.8) / 2
end
@kernel whole(q::V, x, y) = begin
    lp::Float64 = -sum(abs2, (y .- q[1] .- q[2] .* x) ./ 3) / 2
end
@kernel quarter(q::V, x, y) = begin
    lp::Float64 = -sum(abs2, (y .- q[1] .- q[2] .* x) ./ 4) / 2
end
@kernel large(q::V, x, y) = begin
    lp::Float64 = -sum(abs2, (y .- q[1] .- q[2] .* x) ./ 1.7e308 .* 1.0e300) / 2
end
@kernel given(q::V, x, y, s::Float64) = begin
    lp::Float64 = -sum(abs2, (y .- q[1] .- q[2] .* x) ./ s) / 2
end
@kernel short(q::Vector{Float32}, x, y) = begin
    lp::Float32 = -sum(abs2, (y .- q[1] .- q[2] .* x) ./ 0.8f0) / 2
end
@kernel near_the_end(q::V, w::Float64, t::Float64) = begin
    lp::Float64 = (q[1] * w / 0.11) * t
end
@kernel near_the_end32(q::Vector{Float32}, w::Float32, t::Float32) = begin
    lp::Float32 = (q[1] * w / 0.03f0) * t
end
@kernel cancels(q::V, w::Float64, t::Float64) = begin
    b = q[1] * w
    lp::Float64 = b - (b / 49.0) * t
end
@kernel cancels32(q::Vector{Float32}, w::Float32, t::Float32) = begin
    b = q[1] * w
    lp::Float32 = b - (b / 41f0) * t
end
@kernel shared_factor(q::V, y::V, a::Float64, b::Float64) = begin
    lp::Float64 = -sum(abs2, (y .- (q[1] + q[2]^2)) ./ a .* b) / 2
end
end
module ShorterBare
using ReactiveKernels
@kernel roots(q::Vector{Float64}) = begin
    v = sqrt.(q)
    lp::Float64 = sum(v)
end
end
module ShorterDot
using ReactiveKernels
using LinearAlgebra: dot
@kernel straight_line(q::Vector{Float64}, x, y) = begin
    lp::Float64 = -sum(abs2, y .- q[1] .- q[2] .* x) / 2
end
end
module Shorter32
using ReactiveKernels
const V = Vector{Float32}
@kernel branch(q::V, y::V, flag::Bool) = begin
    s = flag ? q[1] : sum(ifelse.(q .> 0, q .^ 2 ./ 2, 0.1f0 .* y))
    lp::Float32 = 3 * s * s
end
end

source_of(g) = join((string(r.source) for r in g.graph.recipes), "\n")
# The slope of `f` in every entry of `q`, from two values close by.
function by_differences(f, q; h = 1e-6)
    map(eachindex(q)) do i
        up, down = copy(q), copy(q)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / 2h
    end
end
function agrees(kernel, q, args...; name = :q)
    g = gradient_kernel(kernel; active = name)
    value, slopes = prepare(g)(q, args...)
    f(x) = prepare(kernel)(x, args...)
    value ≈ f(q) && isapprox(slopes, by_differences(f, q); rtol = 1e-7, atol = 1e-7)
end

@testset "a quotient multiplied back, and one total for two" begin
    g = gradient_kernel(Shorter.scaled; active = :q)
    # `sum(abs2, z)` of the density is also the slope in the scale.
    @test !occursin("dot", source_of(g)) && count("abs2", source_of(g)) == 1
    @test agrees(Shorter.scaled, [0.3, -0.2], [0.5, -1.0, 2.0]) && agrees(Shorter.scaled, [0.3, -0.2], [0.5])
    @test prepare(g)([0.3, -0.2], Float64[]) == (0.0, [0.0, 0.0])
    # Where `exp(q[2])` is infinite, `z / s * s` would be `NaN`.
    @test prepare(g)([0.3, 800.0], [0.5, 1.0]) == (-1600.0, [0.0, -2.0])
    @test all(isnan, last(prepare(g)([0.3, 0.1], [0.5, NaN])))
end

@testset "a scale of 0, infinite or NaN, and rows that are not finite, as Enzyme has them" begin
    g = prepare(gradient_kernel(Shorter.scaled; active = :q))
    enzyme = ad_value_and_gradient_kernel(Shorter.scaled, AutoEnzyme(); active = :q, want = :lp)
    for (scale, y) in ((-800.0, [0.5, 1.0]), (-800.0, [0.3, 0.3]), (800.0, [0.5, 1.0]), (NaN, [0.5, 1.0]),
            (Inf, [0.5, 1.0]), (-Inf, [0.5, 1.0]), (0.1, [0.5, NaN]), (0.1, [0.5, Inf]), (0.1, [0.5, 1.0]))
        value, slopes = g([0.3, scale], y)
        theirs, expected = enzyme([0.3, scale], y)
        @test isapprox(value, theirs; nans = true) && isapprox(slopes, expected; nans = true)
    end
end

# `x / s * s` would be infinite, or 0, where only the quotient is out of range.
@testset "a quotient that is out of range by itself" begin
    g = prepare(gradient_kernel(Shorter.sum_of_quotients; active = :q))
    for power in (200, -200)
        s, y = exp(log(10.0) * power), [2.0, 3.0]
        x = y ./ s                                      # 1e-200, or 1e200
        value, slopes = g([0.0, log(10.0) * power], y)
        @test !(sum(x) / s * s ≈ sum(x))
        @test value ≈ sum(x) && slopes ≈ [-2 / s, -sum(x)]
    end
end

# `x / y / y` is 0 for `y = exp(400)`, and what it is multiplied by brings `y` back.
@testset "the slope of a quotient in the number below" begin
    slopes(kernel, args...; simplify = true) = last(prepare(gradient_kernel(kernel; active = :q); simplify)(args...))
    # The entries are far apart: each is compared by itself.
    close(got, right) = got isa Vector{Float64} && length(got) == length(right) && all(isapprox.(got, Float64.(right); rtol = 1e-13))
    for simplify in (true, false), q in ([-700.0, 0.5], [700.0, -40.0], [-300.0], [-600.0], Float64[])
        @test close(slopes(Shorter.log_of_quotient, q; simplify), 1 ./ (1 .+ exp.(big.(q))))
        @test close(slopes(Shorter.log1p_of_quotient, q; simplify), -1 ./ (1 .+ exp.(-big.(q))))
    end
    @test agrees(Shorter.log_of_quotient, [-3.0, 0.5, 2.0])
    y, w = [1e300, 1e-300, 2.0], [1.5, 3.0, 4.0]
    for q in ([720.0, -720.0, 1.0], [800.0, -760.0, 400.0], [400.0, 0.0, -300.0])
        right = -big.(w) .* big.(y) .* exp.(-big.(q))
        @test close(slopes(Shorter.weighted_quotients, q, y, w), right)
        @test close(slopes(Shorter.weighted_numbers, q, y, w), [right[1], right[2], right[3] / w[2]])
    end
    @test slopes(Shorter.weighted_quotients, Float64[], Float64[], Float64[]) == Float64[]
    enzyme = ad_value_and_gradient_kernel(Shorter.weighted_quotients, AutoEnzyme(); active = :q, want = :lp)
    near = ([0.5, -1.0], [1.0, 2.0], [3.0, -0.5])
    @test slopes(Shorter.weighted_quotients, near...) ≈ last(enzyme(near...)) && agrees(Shorter.weighted_quotients, near...)
end

# What is right here stands beside what is not: close to the point, the slopes are right.
@testset "the slope of an inverse of which only a part is read" begin
    slope(kernel, q, w) = last(prepare(gradient_kernel(kernel; active = :q))([q, 2q, 4q], w))
    for s in (1e-200, 2.0, 1e200)
        @test slope(Shorter.log_of_column, s, [1.0 5.0; 2.0 7.0; 4.0 8.0]) ≈ -1 ./ [s, 2s, 4s] rtol = 1e-14
    end
    for s in (1f-25, 2f0, 1f25)
        @test slope(Shorter.log_of_column32, s, Float32[1 5; 2 7; 4 8]) ≈ -1 ./ [s, 2s, 4s] rtol = 1f-6
    end
end

@testset "the slope of a logarithm, where a step in between is 0 or infinite" begin
    slopes(kernel, active, args...) = last(prepare(gradient_kernel(kernel; active))(args...))
    # Entry by entry, as one can be tiny beside another. A few steps where a number is close to 0.
    near(got, right) = size(got) == size(right) && all(isapprox.(got, Float64.(right); rtol = 1e-13, atol = 4eps(0.0)))
    for q in ([-800.0, 0.5], [-720.0, 5.0], [-40.0, 40.0], [720.0, -5.0], [800.0, 700.0])
        up, down = 1 ./ (1 .+ exp.(-big.(q))), 1 ./ (1 .+ exp.(big.(q)))
        @test near(slopes(Shorter.log_of_three_logistic, :q, q), down)
        @test near(slopes(Shorter.log_of_logistics, :q, 1.5, q, [2.0, 3.0]), 3 .* down .+ up)
        @test slopes(Shorter.log_of_logistics, :w, 1.5, q, [2.0, 3.0]) ≈ -2 / 1.5 rtol = 1e-13
        @test near(slopes(Shorter.log_of_weight, :w, [1.5, 4.0], q), [1 / 1.5, 0.25])
        @test near(slopes(Shorter.log_of_weight, :q, [1.5, 4.0], q), [-1, -1])
        @test slopes(Shorter.log_of_one_weight, :w, 1.5, q) ≈ 2 / 1.5 rtol = 1e-13
        @test near(slopes(Shorter.log_of_one_weight, :q, 1.5, q), [-1, -1])
        @test slopes(Shorter.log_of_numbers, :w, 1.5, q[1]) ≈ 1 / 1.5 rtol = 1e-13
        @test slopes(Shorter.log_of_numbers, :q, 1.5, q[1]) ≈ Float64(2down[1] - 1) rtol = 1e-13
    end
    got = slopes(Shorter.log_of_logistic32, :q, Float32[-100, -90, 0.5, 40])
    @test got isa Vector{Float32}
    @test all(isapprox.(got, Float32.(1 ./ (1 .+ exp.(big.([-100, -90, 0.5, 40])))); rtol = 8eps(Float32)))
    # The sum of the weights alone is infinite, that of the slopes is not.
    a = fill(2.0^1023, 2)
    @test slopes(Shorter.log_of_quotients, :w, 4.0, [4.0, 4.0], a) == 2.0^1022
    @test slopes(Shorter.log_of_quotients, :w, 4.0, [4.0, 4.0], -a) == -2.0^1022
    @test slopes(Shorter.log_of_quotients, :w, 4.0, Float64[], Float64[]) == 0
    @test slopes(Shorter.log_of_exponentials, :w, 1.5, zeros(2), a) ≈ 2 * (2.0^1023 / 1.5) rtol = 1e-15
end
@testset "the slope of a logarithm, where each step is an ordinary number" begin
    # The weights nearly cancel, so the sum of the slopes shows how each of them is rounded. The right one is 1.
    u = 2.0^51
    a = [u, u + 1, -2u + 2]
    slope(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :w))(args...))
    for y in ([5.0, 3.0, 3.0], [5.0, 7.0, 11.0])
        @test slope(Shorter.log_of_quotients, 3.0, y, a) === 1.0
        @test slope(Shorter.log_of_quotients_in_cells, 3.0, y, a) === 1.0
        @test slope(Shorter.log_of_quotient_columns, [3.0], permutedims(y), permutedims(a)) == [1.0]
    end
    # The right slope is the largest number.
    @test slope(Shorter.log_of_quotients, 0.75, [1.1, 1.1], [0x1.9800000000001p+1021, 0x1.19fffffffffffp+1023]) === floatmax()
    # A step to the slope is not a normal number in the last three entries: `w / y` in the first of
    # them, `a / (w / y)` in the others, where it is tiny and 0. They are `a / w`, the rest keep every bit.
    w, y = [3.0, 3.0, 3.0, 1.7 * 2.0^-70, 3.0, 3.0], [5.0, 7.0, 3.0, 2.0^1000, 2.0^-1000, 2.0^-1000]
    a = 2.0^-100 .* [u, u + 1, -2u + 2, 1.3, 1.1 * 2.0^40, -0.75]
    @test issubnormal(w[4] / y[4]) && issubnormal(a[5] / (w[5] / y[5])) && a[6] / (w[6] / y[6]) == 0
    terms = slope(Shorter.log_of_quotients_by_entry, w, y, a)
    @test terms[1:3] == ((a ./ (w ./ y)) ./ y)[1:3]
    @test terms[4:6] == a[4:6] ./ w[4:6]
    # Both steps are normal numbers in this one, and only the last division leaves the range.
    @test slope(Shorter.log_of_quotients_by_entry, [1.0], [0.9913264050649684], [floatmax()]) == [floatmax()]
    # What is 0, infinite or `NaN` by right stays so.
    @test isequal(slope(Shorter.log_of_quotients_by_entry, [1.5, 0.0, Inf, NaN], [2.0, 2.0, 2.0, 2.0], [0.0, 3.0, 3.0, 3.0]), [0.0, Inf, 0.0, NaN])
    # Sums that were right because two errors cancelled: the last term was 0 in the first and tiny
    # on the way in the second, and is right now (todo `1ovqamw`).
    for (yn, an, term, right, known) in ((2.0^-1000, -0.75, -0.25, 0.75, 0.5), (2.0^-974, 2.25, 0.75, 1.75, 1.5))
        y, a = [3.0, 3.0, 3.0, yn], 2.0^-100 .* [u, u + 1, -2u + 2, an]
        @test slope(Shorter.log_of_quotients_by_entry, fill(3.0, 4), y, a)[4] * 2.0^100 == term
        got = slope(Shorter.log_of_quotients, 3.0, y, a) * 2.0^100
        @test got in (right, known)
        @test_broken got == right
    end
end
@testset "the slope beside a whole number, where the other number has 32 bits" begin
    g = prepare(gradient_kernel(Shorter.whole_and_short; active = :x))
    value, slope = g([1, 3], Float32[1, 0.5])
    @test value isa Float64
    @test value ≈ 1 + log(2) + log(exp(3) + exp(0.5)) rtol = 1e-15
    @test slope isa Vector{Float32}
    @test slope ≈ Float32[0.5, 1 / (1 + exp(2.5))] rtol = 4eps(Float32)
end
@testset "a slope that is still wrong far out" begin
    slope(kernel, active, args...) = only(last(prepare(gradient_kernel(kernel; active))(args...)))
    @test slope(Shorter.root_of_weight, :w, [1.0], [700.0]) ≈ exp(-350) / 2 rtol = 1e-13
    # The root is 0 there, and so are both slopes. The one in `q` is about -1e-324.
    @test slope(Shorter.root_of_weight, :q, [1e-300], [800.0]) == 0
    @test_broken slope(Shorter.root_of_weight, :w, [1e-300], [800.0]) ≈ exp(150 * log(10) - 400) / 2   # 0
end

@testset "a quotient by what is no product of two entries, or has more of them" begin
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    theirs(kernel, args...) = last(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(args...))
    q, y, v = [0.5, -1.0, 2.0], [1.0, 2.0, 4.0], [3.0, 0.5, -0.25]
    @test slopes(Shorter.over_dot, q, y, v) ≈ y ./ sum(v .* y) ≈ theirs(Shorter.over_dot, q, y, v)
    s = sum(y .* q)
    @test slopes(Shorter.over_own_dot, q, y) ≈ -(sum(y) + 1) .* y ./ s^2 ≈ theirs(Shorter.over_own_dot, q, y)
    Q, u, v = [1.0 2.0 3.0; 4.0 5.0 6.0], [2.0, -3.0], [3.0, 0.5, -0.25]
    @test slopes(Shorter.over_table, Q, u, v) ≈ [1 / a + 1 / b for a in u, b in v] ≈ theirs(Shorter.over_table, Q, u, v)
    @test slopes(Shorter.over_table_of_one, u, u, v) ≈ fill(sum(1 ./ v), 2) ≈ theirs(Shorter.over_table_of_one, u, u, v)
    @test slopes(Shorter.over_table, zeros(0, 3), Float64[], v) == zeros(0, 3)
end

@testset "no entries give 0, whatever they would be multiplied by" begin
    none = Float64[]
    @test last(prepare(gradient_kernel(Shorter.weighted; active = :q))([0.3], none, Inf)) == [0.0]
    @test last(prepare(gradient_kernel(Shorter.weighted; active = :q))([0.3], [1.0, 2.0], Inf)) == [-Inf]
    @test last(prepare(gradient_kernel(Shorter.weighted_twice; active = :q))([0.3], none, none, Inf)) == [0.0]
    for scale in (-800.0, 800.0, Inf, 0.0), kernel in (Shorter.scaled, Shorter.sum_of_quotients)
        @test last(prepare(gradient_kernel(kernel; active = :q))([0.3, scale], none)) == [0.0, 0.0]
    end
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    @test slopes(Shorter.scale_cancels, [0.3, 0.1], none, none, Inf) == [0.0, 0.0]
    @test slopes(Shorter.sum_beside_mean, [0.3], none, [1.0, 2.0]) == [0.0]
    @test slopes(Shorter.weighted_rule, [0.3], Int[], Inf) == [0.0]
    @test slopes(Shorter.weighted_rule, [0.3], [2, 1], 2.0) ≈ [2 * (1 / 0.3 + 1 / 1.3 + 1 / 0.3)]
    @test agrees(Shorter.scale_cancels, [0.3, 0.1], [1.0, 2.0], [0.5, -1.0], 2.0)
    @test agrees(Shorter.sum_beside_mean, [0.3], [1.0, 2.0], [1.0, 2.0])
end

@noinline bytes(f::F, args::A) where {F,A} = (f(args...); @allocated f(args...))

# Whether `g`, a gradient by `q`, gives the same in JavaScript and in the form that runs
# on a GPU as here.
agree_elsewhere(g, q, data...) = agree_elsewhere(isequal, g, q, data...)
# There sums over a matrix are taken in another order.
agree_nearly(g, q, data...) = agree_elsewhere(isapprox, g, q, data...)
function agree_elsewhere(same::Function, g, q, data...)
    value, slopes = prepare(g)(q, data...)
    names = Tuple(g.have_names)
    p = update_in_place(Procedure(:once; inputs = Pair{Symbol,DataType}[n => typeof(x) for (n, x) in zip(names, (q, data...))],
        outputs = (:lp, :slope), body = [Call((:lp, :slope), KernelCallee(g; want = (:lp, :q_bar)), names)]))
    lp, slope = zeros(1), zeros(length(q), 1)
    m = prepare_device(p, 1; storage = storage_needed(p, q, data...))
    column(x) = x isa AbstractArray ? reshape(x, size(x)..., 1) : [x]
    all(iszero, launch!(m, [-1], (lp, slope), map(column, (q, data...)))) || return false
    same(only(lp), value) && same(vec(slope), slopes) || return false
    ReactiveKernelsJS.default_node() === nothing && return true
    there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, data...)])).value
    isapprox(first(there), value; nans = true) && isapprox(last(there), slopes; nans = true)
end

@testset "no entries, in JavaScript and in the form that runs on a GPU" begin
    g = gradient_kernel(Shorter.sum_of_quotients; active = :q)
    @test occursin("unless_empty", source_of(g))
    for (q, y) in (([0.3, 800.0], Float64[]), ([0.3, 0.5], [1.0, 2.0]))
        value, slopes = prepare(g)(q, y)
        @test isempty(y) ? slopes == [0.0, 0.0] : slopes ≈ [-2, 2 * 0.3 - 3] ./ exp(0.5)
        @test agree_elsewhere(g, q, y)
    end
end

# `sum(f, x)` over no entries. Julia throws, but where it has a rule for `f`.
module SumsOfNone
using ReactiveKernels
const V = Vector{Float64}
@kernel of_exp32(q::Vector{Float32}, y::Vector{Float32}) = begin
    lp::Float32 = sum(exp, y .* q[1])
end
@kernel weighted_exp(q::V, y::V) = begin
    lp::Float64 = q[2] * sum(exp, y .* q[1])
end
half(v) = v / 2
@kernel of_exp(q::V, y::V) = begin
    lp::Float64 = sum(exp, y .* q[1])
end
@kernel of_a_function(q::V, y::V) = begin
    lp::Float64 = sum(half, q) * sum(y)
end
@kernel of_data(q::V, y::V) = begin
    lp::Float64 = q[1] * sum(exp, y)
end
@kernel of_a_part(q::V, y::V) = begin
    lp::Float64 = sum(half, view(q, 1:length(y))) + q[1]
end
@kernel of_32_bits(q::Vector{Float32}, y::V) = begin
    lp::Float32 = sum(half, q)
end
@kernel of_a_matrix(q::V, y::V) = begin
    lp::Float64 = sum(half, y .* q')
end
@kernel in_a_loop(q::V, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for k in 1:2
            s += sum(half, y .* q[k])
        end
        s
    end
end
@kernel in_an_arm(q::V, y::V) = begin
    lp = if q[1] > 0
        sum(half, y .* q[2])
    else
        q[1]^2
    end
end
const THROWS = (; of_exp, of_a_function, of_data, of_a_part, of_a_matrix, in_a_loop, in_an_arm)
@kernel squares(q::V, y::V) = begin
    lp::Float64 = sum(abs2, y .* q[1])
end
@kernel distances(q::V, y::V) = begin
    lp::Float64 = sum(abs, y .* q[1])
end
@kernel entries(q::V, y::V) = begin
    lp::Float64 = sum(identity, y .* q[1])
end
@kernel dotted(q::V, y::V) = begin
    lp::Float64 = sum(exp.(y .* q[1]))
end
@kernel from_zero(q::V, y::V) = begin
    lp::Float64 = sum(exp, y .* q[1]; init = 0.0)
end
const ZERO = (; squares, distances, entries, dotted, from_zero)
end
@testset "a sum of `f` over no entries throws as in Julia" begin
    none, y = Float64[], [0.5, 2.0]
    @testset "$name" for (name, k) in pairs(SumsOfNone.THROWS)
        q = [0.3, 0.4]
        without = k === SumsOfNone.of_a_function ? (none, y) : (q, none)
        g, plain = prepare(gradient_kernel(k; active = :q, want = :lp)), prepare(k)
        # The same gradient without entries, with some, and without any again.
        for _ in 1:2
            @test_throws "reducing over an empty collection" plain(without...)
            @test_throws "reducing over an empty collection" g(without...)
            value, slopes = g(q, y)
            @test value ≈ plain(q, y)
            @test slopes ≈ difference(plain, (q, y), 1) rtol = 1e-6
        end
    end
    g = prepare(gradient_kernel(SumsOfNone.of_32_bits; active = :q, want = :lp))
    @test_throws "reducing over an empty collection" g(Float32[], y)
    @test g(Float32[1, 2], y) == (1.5f0, Float32[0.5, 0.5])
    # On every Julia. The kernel throws what Julia does: a `MethodError` on 1.10, an `ArgumentError` on 1.12.
    @test_throws ArgumentError prepare(gradient_kernel(SumsOfNone.of_exp; active = :q, want = :lp))([0.3], none)
    # An arm that does not run throws nothing.
    @test prepare(gradient_kernel(SumsOfNone.in_an_arm; active = :q, want = :lp))([-0.3, 0.4], none) == (0.09, [-0.6, 0.0])
    # Of these Julia's sum is 0, and nothing is asked.
    @testset "$name" for (name, k) in pairs(SumsOfNone.ZERO)
        g = gradient_kernel(k; active = :q, want = :lp)
        @test !occursin("has_entries", source_of(g))
        @test prepare(g)([0.3], none) == (prepare(k)([0.3], none), [0.0]) == (0.0, [0.0])
    end
end

@testset "the slope of a mapped sum keeps its empty check" begin
    for (T, k) in ((Float32, SumsOfNone.of_exp32), (Float64, SumsOfNone.of_exp))
        g = gradient_kernel(k; active = :q, want = :lp)
        # One check serves the value and the slope. Multiplying the sum
        # of the slopes by a checked one needs no second test for zero.
        @test occursin("has_entries", source_of(g))
        @test !occursin("unless_empty", source_of(g))
        q, y = T[0.3], T[0.5, 2]
        slope = prepare(extract(g; want = :q_bar))
        @test_throws ArgumentError slope(q, T[])
        @test slope(q, y) ≈ T[sum(y .* exp.(y .* q[1]))]
        @test_throws ArgumentError slope(q, T[])
    end
    # A factor from the caller need not be finite.
    g = gradient_kernel(SumsOfNone.weighted_exp; active = :q, want = :lp)
    @test occursin("unless_empty", source_of(g))
    slope = prepare(extract(g; want = :q_bar))
    y = [0.5, 2.0]
    z = exp.(y .* 0.3)
    @test slope([0.3, -2.0], y) ≈ [-2 * sum(y .* z), sum(z)]
    @test_throws ArgumentError slope([0.3, Inf], Float64[])
    branch = gradient_kernel(SumsOfNone.in_an_arm; active = :q, want = :lp)
    slope = prepare(extract(branch; want = :q_bar))
    @test slope([-0.3, 0.4], Float64[]) == [-0.6, 0.0]
    @test_throws ArgumentError slope([0.3, 0.4], Float64[])
end

@testset "a sum of `f` over no entries, in JavaScript and in the form that runs on a GPU" begin
    for k in (SumsOfNone.of_exp, SumsOfNone.of_data)
        g = gradient_kernel(k; active = :q, want = :lp)
        @test agree_elsewhere(g, [0.3], [0.5, 2.0])
        ReactiveKernelsJS.default_node() === nothing && continue
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [([0.3], Float64[])]))
        @test there.value === nothing && occursin("reducing over an empty collection", there.message)
    end
end

@testset "a cotangent is a floating-point number, and the two sides of an ifelse have one type" begin
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    @test slopes(Shorter.mean_distance, [0.3], [1.0, 2.0]) == [-1.0]
    @test slopes(Shorter.mean_of_two, [0.3, 0.1], [1.0, 2.0], true) == [-1.0, 0.0]
    @test slopes(Shorter.mean_of_two, [0.3, 0.1], [1.0, 2.0], false) == [0.0, -1.0]
    w = Float32[0.1, 0.3]
    @test slopes(Shorter.weights32, [0.5, -0.5], w) == [Float64(w[1]), 2 * Float64(w[2])]
    # One side is in 32 bits and the other in 64: both keep their digits.
    @test slopes(Shorter.two_types, [0.5, -0.5], w, w, [0.1, -0.3]) == [Float64(w[1]), -0.3]
end

@testset "two values of 32 bits meet on the way back to 64: $name" for name in sort!(collect(keys(Shorter.BY_DATA)))
    g = gradient_kernel(Shorter.BY_DATA[name]; active = :q)
    right = Dict(
        :product => (q, w, v, X) -> w .* v, :square => (q, w, v, X) -> w .^ 2, :quotient => (q, w, v, X) -> w ./ v,
        :below => (q, w, v, X) -> [sum(w .* v) / q[2], -q[1] * sum(w .* v) / q[2]^2],
        :added => (q, w, v, X) -> w .+ v, :taken_off => (q, w, v, X) -> w .- v, :summed => (q, w, v, X) -> [sum(w), sum(v)],
        :whole_number => (q, w, v, X) -> 3 .* w, :matrix => (q, w, v, X) -> X' * w, :matrix_and_product => (q, w, v, X) -> v .* (X' * w),
        :rows => (q, w, v, X) -> vec(sum(X; dims = 2)), :columns => (q, w, v, X) -> vec(sum(X; dims = 1)),
        :table => (q, w, v, X) -> w .* v ./ (q .^ 2 .+ v .^ 2),
        :exponent => (q, w, v, X) -> v .^ q .* log.(v), :solve => (q, w, v, X) -> LowerTriangular(X)' \ w,
        :shift => (q, w, v, X) -> [X[1, 1] + X[2, 2], 0], :unit => (q, w, v, X) -> [X[1, 1] + X[2, 2], 0], :folded => (q, w, v, X) -> (X + X') * q,
        # The density itself adds up the slope in `q[2]` in 32 bits.
        :own_squares => (q, w, v, X) -> [sum(w .^ 2), sum(Float32.(w) .^ 2)],
        :row => (q, w, v, X) -> w .* sum(v), :numbers => (q, w, v, X) -> [w[1] * v[1], w[2] / v[2]], :loop => (q, w, v, X) -> w .* v)
    right[:loop_below] = right[:below]
    close(got, truth) = got isa Vector{Float64} && all(isapprox.(got, Float64.(truth); rtol = 8eps()))
    q, X = [0.3, 1.7], Float32[0.1 0.2; 0.7 0.9]
    # The products of the last pair are beyond the numbers of 32 bits.
    for (w, v) in ((Float32[0.1, 0.7], Float32[0.3, 1.1]), (Float32[1f25, 3f22], Float32[1f20, 7f18]))
        args = (q, w, v, X)
        value, slopes = prepare(g; simplify = false)(args...)
        @test close(slopes, right[name](big.(q), big.(w), big.(v), big.(X)))
        @test close(last(prepare(g)(args...)), slopes) && value ≈ only(prepare(Shorter.BY_DATA[name])(args...))
        fixed = prepare_nonallocating(g, args...)
        @test last(fixed(args...)) ≈ slopes && bytes(fixed, args) == 0
    end
end

@testset "one addition for each place" begin
    g = gradient_kernel(Shorter.same_entry; active = :q)
    @test last(prepare(g)([0.5])) == [2 + 2 * 0.5 + 3]       # `q[1]` is `q[end]`
    @test last(prepare(g)([0.5, 0.25])) == [5.0, 0.5]
    g = gradient_kernel(Shorter.by_group; active = :q, types = (; k = Vector{Int32}))
    @test count("add_at!", source_of(g)) == 1
    q, group = [0.5, -1.0, 2.0], [3, 1, 3, 3]
    k = Int32[2_000_000_000, 1, 2_000_000_000, 5]             # their sum is no `Int32`
    # Each read gives `k`, `2 * q` and 1.
    @test last(prepare(g)(q, group, k)) == [1 + 2 * 0.5 + 1, 0.0, (4.0e9 + 5) + 3 * 2 * 2.0 + 3]
    @test last(prepare(g)(q, Int[], Int32[])) == zeros(3)
end

@testset "a sum that goes into one entry is added up where the entries are computed" begin
    q = [0.3, 0.8]
    for (X, Y) in ((Float64, Float64), (Float32, Float64), (Int32, Float64), (UInt8, Float32))
        g = gradient_kernel(Shorter.straight_line; active = :q, types = (; x = Vector{X}, y = Vector{Y}))
        # Beside a write a `dot` runs as a loop of its own.
        @test !any(l -> occursin("add_at!", l) && occursin(r"\bdot\(", l), split(source_of(g), "\n"))
        enzyme = ad_value_and_gradient_kernel(Shorter.straight_line, AutoEnzyme(); active = :q, want = :lp)
        for n in (0, 1, 10, 1025)
            x, y = X[mod(7i, 5) for i in 1:n], Y[mod(3i, 7) / 4 for i in 1:n]
            f = prepare_nonallocating(g, q, x, y)
            r = big.(y) .- big(q[1]) .- big(q[2]) .* big.(x)
            value, slopes = f(q, x, y)
            @test value ≈ -sum(abs2, r) / 2 rtol = 1e-13
            @test isapprox(slopes, [sum(r), sum(r .* x)]; rtol = 1e-13)
            X === Y === Float64 && @test isapprox(slopes, last(enzyme(q, x, y)); rtol = 1e-13)
            @test bytes(f, (q, x, y)) == 0
        end
    end
    g = gradient_kernel(Shorter.straight_line; active = :q, types = (; x = Vector{Float64}, y = Vector{Float64}))
    @test all(isnan, last(prepare(g)(q, [1.0, NaN], [2.0, 3.0])))
    @test isequal(last(prepare(g)(q, [1.0, 2.0], [Inf, 3.0])), [Inf, Inf])
    # These add up without rounding, in whatever order.
    @test agree_elsewhere(g, [0.5, 0.25], [1.0, 2.0, 3.0], [1.0, 0.5, -2.0])
    # The differences are not kept, also where the slope is the bare sum of them and where
    # the kernel's module knows `dot` by its plain name.
    x, y = [mod(7i, 5) / 4 for i in 1:10^5], [mod(3i, 7) / 4 for i in 1:10^5]
    for kernel in (Shorter.straight_line, ShorterDot.straight_line)
        f = prepare_nonallocating(gradient_kernel(kernel; active = :q, types = (; x = typeof(x), y = typeof(y))), q, x, y)
        f(q, x, y)
        # Not what the names in it stand for: from Julia 1.12 on `summarysize` follows them to everything in their module.
        @test Base.summarysize(f; exclude = Union{DataType,Core.TypeName,Core.MethodInstance,Core.Binding}) < sizeof(x)
    end
end

# Adding several numbers at a time needs loops without bounds checks. `Pkg.test` forces the checks, and then a sum is added one number after
# the other, a long one in blocks of 1,024, which loses more last digits. There ours may be off by as much as a plain loop over the same numbers.
const ONE_BY_ONE = Base.JLOptions().check_bounds == 1
function added_one_by_one(q, x, y)
    slopes = zeros(2)
    for i in eachindex(x, y)
        d = y[i] - q[1] - q[2] * x[i]
        slopes[1] += d
        slopes[2] += d * x[i]
    end
    slopes
end
function added_one_by_one(f, q)
    total = 0.0
    for v in q
        total += f(v)
    end
    total
end

@testset "the last digits of such a slope" begin
    # In units of `eps` of the sum of the absolute terms. With 30,000 sets of 100 random rows:
    # mean 0.43 and 99 % of the sets below 1.33, 0.43 and 1.35 with BLAS's `dot` as before, 0.40
    # and 1.27 for Enzyme. With 6,000 sets of 1,000 rows 0.53 and 1.71, 0.53 and 1.71, 0.49 and 1.64.
    q = [0.3, 0.8]
    g = gradient_kernel(Shorter.straight_line; active = :q, types = (; x = Vector{Float64}, y = Vector{Float64}))
    enzyme = ad_value_and_gradient_kernel(Shorter.straight_line, AutoEnzyme(); active = :q, want = :lp)
    for n in (10, 10_000)
        x, y = [sin(0.3i) for i in 1:n], [sin(0.7i) + cos(1.7i) / 2 for i in 1:n]
        terms = big.(y) .- big(q[1]) .- big(q[2]) .* big.(x)
        exact, scale = [sum(terms), sum(terms .* x)], [sum(abs, terms), sum(abs, terms .* x)]
        off(slopes) = Float64(maximum(abs.(slopes .- exact) ./ scale)) / eps()
        slopes, d = last(prepare_nonallocating(g, q, x, y)(q, x, y)), y .- q[1] .- q[2] .* x
        @test off(slopes) <= 2.5
        @test off([sum(d), dot(d, x)]) <= 2.5
        @test off(slopes) <= off(last(enzyme(q, x, y))) + 1
        @test isapprox(slopes, by_differences(p -> prepare(Shorter.straight_line)(p, x, y), q; h = 1e-3); rtol = 1e-7, atol = 1e-7)
    end
    # A single set says little, so many are compared by their mean and the mark that 99 % are below.
    n, sets = 100, 3_000
    any_number(i, k) = 4 * mod(sin(12.9898i + 78.233k) * 43758.5453, 1) - 2
    f, theirs = prepare_nonallocating(g, q, zeros(n), zeros(n)), enzyme
    errors = map(1:sets) do k
        x, y = [any_number(i, k) for i in 1:n], [any_number(i, k + sets) for i in 1:n]
        terms = big.(y) .- big(q[1]) .- big(q[2]) .* big.(x)
        exact, scale = [sum(terms), sum(terms .* x)], [sum(abs, terms), sum(abs, terms .* x)]
        map(h -> Float64(maximum(abs.(h(q, x, y) .- exact) ./ scale)) / eps(), (last ∘ f, last ∘ theirs, added_one_by_one))
    end
    ours, others, plain = (getindex.(errors, i) for i in 1:3)
    mark(e) = sort(e)[ceil(Int, 0.99 * sets)]
    @test sum(ours) / sets <= sum(ONE_BY_ONE ? plain : others) / sets + 0.1
    @test mark(ours) <= (ONE_BY_ONE ? mark(plain) + 0.1 : 1.4)
    # Enzyme's mark is printed and not compared. It moves with the processor and with the versions of Julia and Enzyme, and ours does
    # not follow. For these sets, which are fixed, ours and Enzyme's: 1.001 and 1.728 on `znver5` with Julia 1.10.12, 1.001 and 1.026
    # on `znver5` with 1.12.7, 0.997 and 0.746 on `icelake-server` with 1.12.7 (all Enzyme 0.13.233), 0.997 and 0.790 on
    # `icelake-client`, 1.001 and 0.854 on `znver5`, which Julia 1.10.14 calls `generic` (both 1.10.14 and `dogfood` 0.13.228).
    # Whether ours can add as Enzyme does there: todo `0bnlnnz`.
    println("last digits of a slope, 99 % of ", sets, " sets are below: ", round(mark(ours); digits = 4), " eps, Enzyme's ", round(mark(others); digits = 4),
            " eps, one number after the other ", round(mark(plain); digits = 4), " eps (", Sys.CPU_NAME, ", Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme),
            ONE_BY_ONE ? ", bounds checks forced)" : ")")
end

@testset "the last digits of a value that is a bare sum" begin
    # It is added up in the loop over the entries, the kernel's own value after that loop. With
    # 100 numbers the two differed in 46 % of 3,000 sets, with 3 and with 10 in none. That holds
    # for roots and a processor that adds 4 numbers at a time: with 2 at a time they differ from
    # 4 numbers on, and products, which are rounded once with the addition, differ with 2.
    # The mean error with 100, 1,000 and 100,000 numbers was 0.36, 0.73 and 0.92 `eps`, 0.31,
    # 0.66 and 0.24 for the kernel's own value and 0.34, 0.68 and 1.33 for Enzyme's.
    g = gradient_kernel(ShorterBare.roots; active = :q)
    for (n, sets, limit) in ((3, 20, 0), (10, 20, 3), (100, 20, 3), (1000, 20, 4), (100_000, 5, 8))
        f, kernel = prepare_nonallocating(g, ones(n)), prepare_nonallocating(ShorterBare.roots, ones(n); want = :lp)
        for k in 1:sets
            q = [5.1 + 5sin(0.7i * k + k) for i in 1:n]
            (value, slopes), own, exact = f(q), kernel(q), sum(big, sqrt.(q))
            @test abs(value - own) <= limit * eps() * own
            known = max(limit, 3) * eps() * exact
            ONE_BY_ONE && (known = max(known, abs(added_one_by_one(sqrt, q) - exact)))
            @test abs(value - exact) <= known
            @test isapprox(slopes, 0.5 ./ sqrt.(q); rtol = 1e-15)
        end
    end
end

@testset "a slope over a fixed power of two is multiplied by its reciprocal" begin
    q, floats = [0.3, 0.8], (; x = Vector{Float64}, y = Vector{Float64})
    slope_lines(g) = join(filter(contains("add_at!"), split(source_of(g), "\n")), "\n")
    reciprocal = ReactiveKernelsDerivatives.reciprocal
    @test reciprocal(Float64, 0.25) === 4.0 && reciprocal(Float32, 0.25) === 4f0 && reciprocal(Float64, -4) === -0.25
    # Any other reciprocal is rounded. Nor where it is no number of full length, and not for a number only known in a call.
    @test all(isnothing, (reciprocal(Float64, c) for c in (0.8, 0.11, 3, 49, 0, 0.0, 1, 1.0, 1e-310, 2.0^-1030, 2.0^1023, Inf, NaN, :s)))
    @test reciprocal(Float32, 1e-39) === reciprocal(Float32, 2.0^127) === nothing
    # The product is the quotient, bit for bit.
    for T in (Float32, Float64), c in (2, 0.5, -8, 2.0^60, 2.0^-60), x in T[1.7, 3, floatmax(T), nextfloat(zero(T)), floatmin(T), 0, -0.0, Inf]
        @test x * reciprocal(T, c) === x / T(c)
    end
    for (kernel, c) in ((ShorterFixed.scale, 0.8), (ShorterFixed.whole, 3), (ShorterFixed.quarter, 4)),
            (X, Y) in ((Float64, Float64), (Int32, Float64), (UInt8, Float32))
        g = gradient_kernel(kernel; active = :q, types = (; x = Vector{X}, y = Vector{Y}))
        product = c == 4
        @test occursin("* $(1 / c)", source_of(g)) == product && occursin("/", slope_lines(g)) == !product
        enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
        for n in (0, 1, 10, 10_000)
            x, y = X[mod(7i, 5) for i in 1:n], Y[sin(0.7i) + cos(1.7i) / 2 for i in 1:n]
            f = prepare_nonallocating(g, q, x, y)
            value, slopes = f(q, x, y)
            # How many rows are added up at a time, and so the order, is the processor's. In any order an
            # addition is off by at most half a unit of the sum of the magnitudes, which `off` counts in.
            # What is off in a term itself comes to less than 4 units here.
            limit = n / 2 + 4
            # The value keeps the division.
            own = prepare_nonallocating(kernel, q, x, y; want = :lp)(q, x, y)
            @test n <= 1 ? value === own : abs(value - own) <= 2 * limit * eps() * abs(own)
            z = (y .- q[1] .- q[2] .* x) ./ c
            terms = (big.(y) .- big(q[1]) .- big(q[2]) .* big.(x)) ./ big(c)^2
            exact, scale = [sum(terms), sum(terms .* x)], [sum(abs, terms), sum(abs, terms .* x)]
            off(slopes) = n == 0 ? Float64(maximum(abs, slopes)) : Float64(maximum(abs.(slopes .- exact) ./ max.(scale, floatmin()))) / eps()
            # One row has no order. The division stands before the product with `x` or behind it.
            @test off(slopes) <= (n <= 1 ? off([sum(z) / c, sum(z .* x) / c]) + 1 : limit)
            X === Y === Float64 && @test off(last(enzyme(q, x, y))) <= limit
            @test bytes(f, (q, x, y)) == 0
        end
    end
    # `t / 0.11` is the largest number, and `t` times the reciprocal of 0.11 is infinite. So is what comes behind it.
    for (kernel, t, c) in ((ShorterFixed.near_the_end, 1.9774624483485473e307, 0.11), (ShorterFixed.near_the_end32, 1.020847f37, 0.03f0))
        f = prepare(gradient_kernel(kernel; active = :q, want = :lp))
        for w in (one(t), floatmin(t))
            @test only(last(f(zeros(typeof(t), 1), w, t))) === t / c * w
        end
    end
    # `1 - t / 49` is 0, and `1 - t * inv(49)` times a large number is not.
    for (kernel, t, w) in ((ShorterFixed.cancels, 49.0, 2.0^53), (ShorterFixed.cancels32, 41f0, 2f0^24))
        @test last(prepare(gradient_kernel(kernel; active = :q, want = :lp))([t], w, t)) == [0]
    end
    large = gradient_kernel(ShorterFixed.large; active = :q, types = floats)
    @test count("/ 1.7e308", source_of(large)) == 3
    @test isapprox(last(prepare(large)(q, [0.5, 1.0], [2.0, 3.0])), [3.2, 2.55] .* (1e300 / 1.7e308)^2; rtol = 1e-14)
    given = gradient_kernel(ShorterFixed.given; active = :q, types = floats)
    @test count("/ s", source_of(given)) == 3
    @test isapprox(last(prepare(given)(q, [0.5, 1.0], [2.0, 3.0], 0.8)), [3.2, 2.55] ./ 0.64; rtol = 1e-14)
    short = gradient_kernel(ShorterFixed.short; active = :q, types = (; x = Vector{Float32}, y = Vector{Float32}))
    slopes = last(prepare(short)(Float32[0.3, 0.8], Float32[0.5, 1], Float32[2, 3]))
    @test slopes isa Vector{Float32} && isapprox(slopes, [3.2, 2.55] ./ 0.64; rtol = 1e-6)
    # Other targets print the product. One row, so that there is no order of adding up.
    @test agree_elsewhere(gradient_kernel(ShorterFixed.scale; active = :q, types = floats), q, [0.7], [1.9])
    @test agree_elsewhere(gradient_kernel(ShorterFixed.quarter; active = :q, types = floats), [0.5, 0.25], [1.0, 2.0, 3.0], [1.0, 0.5, -2.0])
end

# A limit that the documentation of `gradient_kernel` names: the factor `b` that all entries
# share is multiplied with their sum. Entry by entry, as with Enzyme, the slope is finite.
@testset "a shared factor near the largest number" begin
    g = gradient_kernel(ShorterFixed.shared_factor; active = :q, want = :lp)
    enzyme = ad_value_and_gradient_kernel(ShorterFixed.shared_factor, AutoEnzyme(); active = :q, want = :lp)
    q, y, n = [0.0, 0.0], ones(100), 100
    # `100 * b` is above the largest number, and then below it.
    for (b, fits) in ((floatmax() / 64, false), (floatmax() / 128, true))
        by_entry = [sum((y .* b) ./ b), 0.0]
        @test by_entry ≈ [n, 0] && last(enzyme(q, y, b, b)) ≈ by_entry
        for run in (prepare(g), prepare_nonallocating(g, q, y, b, b))
            value, slopes = run(q, y, b, b)
            @test value ≈ -n / 2
            # `q[2]^2` has the slope 0 here, and 0 times infinity is `NaN`.
            @test fits ? slopes ≈ by_entry : slopes[1] == Inf && isnan(slopes[2])
        end
    end
end

@testset "the side that is not chosen adds nothing" begin
    # The slope of `sqrt` at 0 is infinite, and `0 * Inf` is `NaN`.
    g = prepare(gradient_kernel(Shorter.one_side; active = :x))
    @test last(g([0.0, 4.0, 0.0], [2.0, -1.0, 0.5])) == [3 + 1, -0.25, 3 + 1]
    @test agrees(Shorter.huber, [0.2], [0.5, 3.0, -2.0]) && agrees(Shorter.huber, [0.2], Float64[])
end

@testset "a branch runs once" begin
    q, y = [0.3, -0.7, 1.1], [0.2, 0.9, -0.4]
    for flag in (true, false)
        @test agrees(Shorter.entries, q, flag)
        @test agrees(Shorter.later_factor, q, y, flag) && agrees(Shorter.later_factor, q[1:1], y[1:1], flag)
        @test agrees(Shorter.size_known_later, q, y, flag)
        @test agrees(Shorter.gives_an_array, q, y, flag)
        for other in (true, false)
            @test agrees(Shorter.in_each_other, q, y, flag, other)
            @test agrees(Shorter.array_of_branches, q, y, flag, other)
        end
        for K in (UInt8, Int32)
            k = K[K === UInt8 ? 200 : 50_000, 3, 7]
            g = prepare(gradient_kernel(Shorter.counts_in_a_branch; active = :q, types = (; k = Vector{K})))
            @test last(g(q, k, flag)) == (flag ? Float64.(k) .^ 2 : [Float64(k[1])^2, 0.0, 0.0])
        end
        q32, y32 = Float32.(q), Float32.(y)
        value, slopes = prepare(gradient_kernel(Shorter32.branch; active = :q))(q32, y32, flag)
        s = flag ? q32[1] : sum(ifelse.(q32 .> 0, q32 .^ 2 ./ 2, 0.1f0 .* y32))
        @test value isa Float32 && slopes isa Vector{Float32}
        @test slopes ≈ 6s .* (flag ? Float32[1, 0, 0] : ifelse.(q32 .> 0, q32, 0.0f0))
    end
    later = source_of(gradient_kernel(Shorter.later_factor; active = :q))
    @test count("tanh", later) == 1
    # A single entry read in a branch comes back as a number.
    @test count("zero", source_of(gradient_kernel(Shorter.entries; active = :q))) == 1
    different = prepare(gradient_kernel(Shorter.different_sizes; active = :q))
    @test_throws DimensionMismatch different([1.0], y, true)
    @test last(different([1.0], y, false)) == [1.0]
end

@testset "an entry that only one arm reads" begin
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    @test slopes(Shorter.third_or_first, [0.5], false) == [1.0]
    @test slopes(Shorter.third_or_first, [0.5, 0.1, 0.2], true) == [0.0, 0.0, 2.0]
    @test_throws BoundsError slopes(Shorter.third_or_first, [0.5], true)
    @test_throws BoundsError slopes(Shorter.third_or_first, Float64[], false)
    @test slopes(Shorter.one_or_none, Float64[], 1, false) == Float64[]
    @test slopes(Shorter.one_or_none, [0.5, 0.25], 7, false) == [0.0, 0.0]
    @test slopes(Shorter.one_or_none, [0.5, 0.25], 2, true) == [0.0, 0.5]
    @test slopes(Shorter.one_of_a_matrix, [1.0 2.0], false) == [0.0 0.0]
    @test slopes(Shorter.one_of_a_matrix, [1.0 2.0; 3.0 4.0], true) == [0.0 0.0; 18.0 0.0]
    @test !occursin("add_if!", source_of(gradient_kernel(Shorter.read_by_both; active = :q)))
    @test_throws ArgumentError slopes(Shorter.one_arm_throws, [0.5, 0.25], false)
    @test slopes(Shorter.one_arm_throws, [0.5, 0.25], true) == [0.0, 1.0]
    for flag in (true, false)
        @test agrees(Shorter.read_by_both, [0.3, 0.7], flag)
        @test agrees(Shorter.two_results, [0.3, -0.7], [0.2, 0.9], flag)
    end
    if ReactiveKernelsJS.default_node() !== nothing
        source = ReactiveKernels.js_source(gradient_kernel(Shorter.third_or_first; active = :q); name = :f)
        for args in (([0.5], false), ([0.5, 0.1, 0.2], true))
            @test last(only(ReactiveKernels.js_run(source, :f, [args])).value) == slopes(Shorter.third_or_first, args...)
        end
    end
end

@testset "a loop that calls a function converts no whole numbers" begin
    q = [0.3, -1.2, 0.7]
    for k in ([3, 0, 2], Int32[3, 0, 2], UInt8[3, 0, 2], [3.0, 0.0, 2.0])
        g = gradient_kernel(Shorter.counts; active = :q, types = (; k = typeof(k)))
        text = source_of(g)
        @test occursin(r"^(\w+ = )?k \.\+ 1\.0$"m, text) == (eltype(k) <: Integer)
        @test occursin(r"^(\w+ = )?\S*called\.\(v\w*\)$"m, text) == (eltype(k) <: Integer)
        value, slopes = prepare(g)(q, k)
        @test value ≈ sum(k .* q .- exp.(q) .- log.(k .+ 2.0)) && slopes ≈ k .- exp.(q)
    end
    @test prepare(gradient_kernel(Shorter.counts; active = :q, types = (; k = Vector{Int})))(Float64[], Int[]) == (0.0, Float64[])
end

@testset "what an arm does not read gets 0, also times infinity" begin
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    q, y = [0.3, -0.7], [1.0, 2.0]
    @test slopes(Shorter.weighted_arm, q, y, Inf, false) == [0.0, 0.0]
    @test slopes(Shorter.weighted_arm, q, y, Inf, true) == [Inf, Inf]
    @test slopes(Shorter.weighted_rows, q, Float64[], Inf, true) == [0.0, 0.0]
    @test slopes(Shorter.weighted_rows, q, y, Inf, true) == [-Inf, 0.0]
    @test slopes(Shorter.weighted_group, q, [1, 1], Inf, true) == [Inf, 0.0]
    @test slopes(Shorter.weighted_group, q, [1, 1], Inf, false) == [Inf, 0.0]
    @test all(isnan, slopes(Shorter.weighted_arm, q, y, NaN, true))
    for flag in (true, false)
        @test agrees(Shorter.weighted_arm, q, y, 1.5, flag)
        @test agrees(Shorter.weighted_rows, q, y, 1.5, flag)
        @test agrees(Shorter.weighted_group, q, [1, 2, 1], -1.5, flag)
    end
    enzyme = ad_value_and_gradient_kernel(Shorter.weighted_arm, AutoEnzyme(); active = :q, want = :lp)
    for (w, flag) in ((1.5, true), (1.5, false), (Inf, true), (Inf, false))
        @test slopes(Shorter.weighted_arm, q, y, w, flag) ≈ last(enzyme(q, y, w, flag))
    end
    g = gradient_kernel(Shorter.weighted_rows; active = :q)
    @test occursin("scaled_slope", source_of(g))
    for flag in (true, false)
        @test agree_elsewhere(g, q, y, 1.5, flag)
        @test agree_elsewhere(g, q, Float64[], Inf, flag)
    end
end

@testset "the cells of a plate are as short as dotted steps" begin
    gradient(kernel) = gradient_kernel(kernel; active = :q)
    q, y = [0.3, -0.7], [1.0, 0.5, -2.0]
    for (cells, dotted, data) in ((Shorter.softplus_cells, Shorter.softplus_dotted, y),
        (Shorter.mixture_cells, Shorter.mixture_dotted, y), (Shorter.count_cells, Shorter.count_dotted, [3, 0, 7]))
        @test prepare(gradient(cells))(q, data) == prepare(gradient(dotted))(q, data)
        @test agrees(cells, q, data)
        @test bytes(prepare_nonallocating(gradient(cells), q, data), (q, data)) == 0
    end
    @test occursin("log1pexp.(", source_of(gradient(Shorter.softplus_cells)))
    @test all(isfinite, last(prepare(gradient(Shorter.softplus_cells))([800.0, 1.0], y)))
    @test occursin("log1pexp.(", source_of(gradient(Shorter.mixture_cells)))
    @test occursin(r"called\.\(v\w*\)"m, source_of(gradient(Shorter.count_cells)))
    # Without cells `log` of -1 does not run, and an infinite weight has nothing to weigh.
    for w in (1.5, Inf), first in (0.3, 0.0, -1.0)
        @test last(prepare(gradient(Shorter.weighted_cells))([first, 1.0], Float64[], w)) == [0.0, 0.0]
    end
    @test agrees(Shorter.weighted_cells, [0.3, 1.0], y, 1.5)
    @test last(prepare(gradient(Shorter.weighted_cells))([0.3, 1.0], [1.0], Inf)) == [Inf, 0.0]
    # What is the same in every cell needs no array of its own.
    @test agrees(Shorter.same_cells, q, y) && !occursin(r"= \S*in_each\.\(\w+, \w+\)$"m, source_of(gradient(Shorter.same_cells)))
end

@testset "an arm keeps no array for its length alone" begin
    q, y, x = [0.3, -0.7], [1.0, 0.5, -2.0], [0.1, 0.2, 0.3]
    for (kernel, args) in ((Shorter.scaled_in_arm, (y,)), (Shorter.rates_in_arm, (y, x)))
        g = gradient_kernel(kernel; active = :q)
        @test !occursin("length(v", source_of(g))
        for flag in (true, false)
            @test agrees(kernel, q, args..., flag)
            none = map(_ -> Float64[], args)
            @test last(prepare(g)(q, none..., flag)) == last(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(q, none..., flag))
        end
    end
    @test_throws DimensionMismatch prepare(gradient_kernel(Shorter.rates_in_arm; active = :q))(q, y, x[1:2], true)
end

# The loop that fills an array runs `exp` several entries at a time if it does little else.
@testset "the operand of exp, if it takes several steps, is an array" begin
    written_out(kernel) = source_of(gradient_kernel(kernel; active = :q))
    @test occursin(r"exp\.\(v\w*\)", written_out(Shorter.rates_in_arm))
    # One of a single step stays where it is.
    source = written_out(Shorter.rates_twice)
    @test count(r"exp\.\(v\w*\)", source) == 1 && occursin(r"exp\.\(\(\.-\)\(\w+\)\)", source)
    q, y, x = [0.3, -0.7], [1.0, 0.5, -2.0], [0.1, 0.2, 0.3]
    @test agrees(Shorter.rates_twice, q, y, x)
    for args in ((q, y, x), (q, randn(1000), randn(1000)))
        g = gradient_kernel(Shorter.rates_twice; active = :q)
        @test bytes(prepare_nonallocating(g, args...), args) == 0
    end
end

@testset "no rows give 0 to all that they are computed from" begin
    slopes(kernel, args...) = last(prepare(gradient_kernel(kernel; active = :q))(args...))
    y = [1.0, 0.5, -2.0]
    for (kernel, at) in ((Shorter.by_quotient, 0.0), (Shorter.by_two, 0.0), (Shorter.by_logarithm, 0.0), (Shorter.by_chain, 0.0),
        (Shorter.by_inverse, 0.0), (Shorter.by_root, 0.0), (Shorter.by_power, 0.0), (Shorter.by_exponential, 800.0))
        enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
        # The kernel's value is 0 whatever `q` is.
        like_enzyme((slopes(kernel, [0.3, at], Float64[]),), (last(enzyme([0.3, at], Float64[])),), ([0.0, 0.0],); tolerance = 0.0)
        @test agrees(kernel, [0.3, 0.7], y)
        @test slopes(kernel, [0.3, 0.7], y) ≈ last(enzyme([0.3, 0.7], y))
    end
    # A 0 in the data is an ordinary number, for Enzyme too.
    enzyme = ad_value_and_gradient_kernel(Shorter.by_factor, AutoEnzyme(); active = :q, want = :lp)
    @test isequal(slopes(Shorter.by_factor, [0.3, 0.0], [0.0]), last(enzyme([0.3, 0.0], [0.0])))
    # Outside the sum Enzyme gives `NaN`. Ours is 0 where the sum itself is the factor;
    # for the power that is the true slope, and elsewhere the value is `NaN` as well and has none.
    for (kernel, value, slope) in ((Shorter.outside_product, NaN, 0.0), (Shorter.outside_quotient, NaN, NaN), (Shorter.outside_power, 0.0, 0.0))
        ours = prepare(gradient_kernel(kernel; active = :q))
        enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
        @test isequal(ours([0.3, 0.0], Float64[]), (value, [0.0, slope]))
        isnan(value) || like_enzyme((last(ours([0.3, 0.0], Float64[])),), (last(enzyme([0.3, 0.0], Float64[])),), ([0.0, slope],); tolerance = 0.0)
        @test agrees(kernel, [0.3, 0.7], y)
        @test last(ours([0.3, 0.7], y)) ≈ last(enzyme([0.3, 0.7], y))
    end
    # One check is enough, around the last product.
    @test count("unless_empty", source_of(gradient_kernel(Shorter.by_chain; active = :q))) <= 2
end

@testset "logaddexp of two numbers, in JavaScript and in the form that runs on a GPU" begin
    g = gradient_kernel(Shorter.pair_of_numbers; active = :q)
    for q in ([0.3, -1.2], [-1.2, 0.3], [2.0, 2.0], [800.0, 0.0])
        @test agree_elsewhere(g, q, [1.0, 0.5])
    end
end

# The way back through `X * q` adds up small matrices itself, several rows at a time, and
# leaves the others to BLAS. The two add in another order, so the last digits may differ
# from those of `transpose(X) * c`.
@testset "the way back through a small matrix" begin
    small = ReactiveKernelsDerivatives.adds_itself
    of(kernel) = gradient_kernel(kernel; active = :q)
    by_hand(q, X, y) = Float64.(transpose(big.(X)) * (big.(y) .- big.(X) * big.(q)))
    g = of(Shorter.line)
    @test occursin("transposed_times", source_of(g))
    enzyme = ad_value_and_gradient_kernel(Shorter.line, AutoEnzyme(); active = :q, want = :lp)
    # Each remainder of four columns, no rows, no columns, and both sides of the limits.
    for (rows, columns, is_small) in ((7, 1, true), (7, 2, true), (5, 3, true), (6, 4, true), (1, 5, true), (4, 7, true), (9, 8, true),
            (3, 50, true), (3, 51, false), (10_000, 1, true), (10_001, 1, false), (2000, 5, true), (0, 3, true), (5, 0, true))
        q, X, y = randn(columns), randn(rows, columns), randn(rows)
        @test small(X, y) == is_small
        value, slopes = prepare(g)(q, X, y)
        @test slopes ≈ by_hand(q, X, y) && slopes ≈ last(enzyme(q, X, y)) && value ≈ -sum(abs2, y .- X * q) / 2
        fixed = prepare_nonallocating(g, q, X, y)
        @test bytes(fixed, (q, X, y)) == 0 && last(fixed(q, X, y)) == slopes
        rows > 0 && columns in (1, 3, 5, 8) && rows < 10 && @test agree_nearly(g, q, X, y)
    end
    q, X, y = randn(5), randn(6, 5), randn(6)
    for (kernel, T, S) in ((Shorter.line32, Float32, Float32), (Shorter.line_mixed, Float64, Float32))
        slopes = last(prepare(of(kernel))(T.(q), S.(X), T.(y)))
        @test slopes isa Vector{T} && slopes ≈ by_hand(T.(q), S.(X), T.(y))
    end
    @test small(Float32.(X), Float32.(y)) && !small(rand(-3:3, 6, 5), y)
    # Of 32 bits beside 64, whatever the size: BLAS takes no such pair.
    for (T, S) in ((Float32, Float64), (Float64, Float32)), (rows, columns) in ((9, 4), (300, 60), (4000, 3), (0, 3), (5, 0))
        A, c = randn(T, rows, columns), randn(S, rows)
        slopes = ReactiveKernelsDerivatives.transposed_times(A, c)
        @test small(A, c) == (T === Float32) && slopes isa Vector{Float64} && slopes ≈ Float64.(transpose(big.(A)) * big.(c))
    end
    g = of(Shorter.line_mixed)
    # JavaScript has no matrix of 32 bits.
    fixed = prepare_nonallocating(g, q, Float32.(X), y)
    @test bytes(fixed, (q, Float32.(X), y)) == 0 && last(fixed(q, Float32.(X), y)) ≈ by_hand(q, Float32.(X), y)
    whole = rand(-3:3, 6, 5)
    @test last(prepare(of(Shorter.line_whole))(q, whole, y)) ≈ by_hand(q, whole, y)
    # What is not finite, in the matrix or in the vector, gives what the product gives.
    dots(A, c) = ReactiveKernelsDerivatives.transposed_times(A, c)
    # Products that nearly cancel leave little beside what rounding does to them, so their sizes say how far off a sum may be.
    as_julia(A, c) = all(((ours, right, sizes),) -> isfinite(right) ? abs(ours - right) <= 8eps(right isa Float32 ? Float32 : Float64) * sizes : isequal(ours, right),
        zip(dots(A, c), transpose(A) * c, transpose(abs.(A)) * abs.(c)))
    for (T, S) in ((Float64, Float64), (Float32, Float32), (Float32, Float64)), columns in (1, 2, 3, 4, 5, 7), bad in (NaN, Inf, -Inf), column in 1:columns
        A, c = randn(T, 6, columns), randn(S, 6)
        A[2, column] = bad
        @test as_julia(A, c)
        # `0 * Inf` is `NaN`, also where the other factor is the 0.
        c[2] = 0
        @test as_julia(A, c) && isnan(dots(A, c)[column])
        A[2, column] = 0
        c[2] = bad
        @test as_julia(A, c) && isnan(dots(A, c)[column])
    end
    @test_throws DimensionMismatch dots(X, y[1:5])
    # A part of a matrix, and one that is not stored column by column.
    X = randn(6, 5)
    @test dots(view(X, 2:5, 1:2:5), y[1:4]) ≈ transpose(X[2:5, 1:2:5]) * y[1:4]
    @test dots(view(X, 1:2:5, :), y[1:3]) ≈ transpose(X[1:2:5, :]) * y[1:3] && dots(X, view(randn(12), 1:2:12)) isa Vector{Float64}
    @test dots(transpose(X), q) == X * q && dots(X', q) == X * q && dots(Diagonal(q), q) == q .^ 2
    @test !any(A -> small(A, q), (transpose(X), X', Diagonal(q)))
    # Rows that keep their numbers: the loop would read others.
    @test !small(view(X, Base.IdentityUnitRange(2:4), :), y[2:4])
end

"Call `f` with the library that `compiler` makes of the C++ `source` of a kernel."
function with_cpp(f, compiler, source)
    mktempdir() do folder
        file(ending) = joinpath(folder, "kernel." * ending)
        write(file("cpp"), source)
        run(`$compiler -std=c++17 -O1 -fPIC -shared -DRK_CPP_MATVEC_LOOP $(file("cpp")) -o $(file("so"))`)
        library = Libc.Libdl.dlopen(file("so"))
        try f(library) finally Libc.Libdl.dlclose(library) end
    end
end

@testset "a mapped sum's empty check stays in the C++ slope" begin
    g = gradient_kernel(SumsOfNone.of_exp; active = :q, want = :lp)
    cpp = ReactiveKernels.cpp_source(extract(g; want = :q_bar); runtime = :portable, name = :slope)
    # The check returns nothing. A C++ local for it had no initializer.
    @test !occursin(r"=\s*;", string(cpp))
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "running the slope requires a C++ compiler"
    else
        with_cpp(compiler, cpp) do library
            symbol(name) = Libc.Libdl.dlsym(library, name)
            ws = ccall(symbol(:slope_workspace_new), Ptr{Cvoid}, ())
            @test ws != C_NULL
            q = [0.3, 0.4]
            try
                for y in (Float64[], [0.5, 2.0], Float64[], [-0.25, 1.5])
                    slopes, taken = fill(-9.0, length(q)), Ref(Int64(-1))
                    status = ccall(symbol(:slope_ws), Cint,
                        (Ptr{Cvoid}, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Int64}),
                        ws, q, length(q), y, length(y), slopes, length(slopes), taken)
                    if isempty(y)
                        @test status == 1
                        @test taken[] == -1 && slopes == [-9.0, -9.0]
                    else
                        @test status == 0 && taken[] == length(q)
                        @test slopes ≈ [sum(y .* exp.(q[1] .* y)), 0.0]
                    end
                end
            finally
                ccall(symbol(:slope_workspace_free), Cvoid, (Ptr{Cvoid},), ws)
            end
        end
    end
end

# The core reads the code of another package's functions by itself, but not that of its own
# packages, which it knows by their UUIDs. So this says something only where this package is
# loaded as itself, and not included into a module, where every function of it would print.
@testset "C++ is given the functions of this package" begin
    @test ReactiveKernels.Emission.is_internal_module(ReactiveKernelsDerivatives)
    compiler = Sys.which("c++")
    q, y = [0.2, -0.3], [0.7, -0.2, 0.5]
    for (kernel, inputs, called) in ((Shorter.two_entries, (q, y), "add_at!"), (Shorter.one_size, ([0.1, 0.2, 0.4], y), "with_one_size"),
        (Shorter.in_an_arm, (q, y), "add_if!"), (Shorter.in_an_arm, (-q, y), "add_if!"), (Shorter.dotted_exp, (q, y), "_native_exp"),
        (Shorter.own_entries, ([0.1, 0.2, 0.4], y), "add_entry!"), (Shorter.one_array, ([0.1, -0.2, 0.4], y), "add_entry!"),
        (Shorter.mean_of_a_row, ([0.1, -0.2, 0.4], y), "for "))
        g = gradient_kernel(kernel; active = :q)
        @test occursin(called, source_of(g))
        cpp = ReactiveKernels.cpp_source(extract(g; want = :q_bar); runtime = :portable, name = :slope)
        compiler === nothing || with_cpp(compiler, cpp) do library
            slopes, taken = zero(first(inputs)), Ref(Int64(0))
            @test ccall(Libc.Libdl.dlsym(library, :slope), Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ptr{Int64}),
                inputs[1], length(inputs[1]), inputs[2], length(inputs[2]), slopes, length(slopes), taken) == 0
            @test slopes ≈ last(prepare(g)(inputs...)) && taken[] == length(slopes)
        end
    end
end

# In the cell of a plate the core can write the slope itself, if it is given the code of what the
# cell calls: `with_plate_reverse(true)`. Without it, Enzyme goes through the plate.
@kernel helpers_in_a_cell(q::Float64, x::Vector{Float64}) = begin
    cells = plate(x) do xi
        ReactiveKernelsDerivatives.softplus_slope(q * xi) + ReactiveKernelsDerivatives.scaled_slope(q, xi) * q +
            ReactiveKernelsDerivatives.unless_zero(q * xi, xi)
    end
    total::Float64 = sum(cells)
end
@testset "the core's reverse of a plate is given the functions of this package" begin
    x, q, d = [0.5, -1.0, 2.0, 0.25, -0.7, 1.3, 0.0, -40.0], 0.7, 1e-5
    f = prepare(helpers_in_a_cell; want = :total)
    @test last.(ReactiveKernels.plate_reverse_report(f)) == ["rule"]
    slope = (f(q + d, x) - f(q - d, x)) / 2d
    for by_the_core in (true, false)
        ReactiveKernels.with_plate_reverse(by_the_core) do
            prepared = prepare_ad(prepare(helpers_in_a_cell; want = :total), AutoEnzyme(; mode = Enzyme.Reverse), q, x; active = :q)
            @test last(ad_value_and_gradient(prepared, q, x)) ≈ slope rtol = 1e-7
        end
    end
end

# JAX changes an array in a loop only where it sees which one a call changes.
@testset "a plate as one loop in JAX: $name" for (name, active, inputs) in ((:own_entries, :q, ([0.1, 0.2, 0.4],)), (:one_array, :q, ([0.1, -0.2, 0.4],)),
        (:mean_of_numbers, (:a, :b, :s), (0.1, -0.2, 0.4)))
    g, y = gradient_kernel(getglobal(Shorter, name); active), [0.7, -0.2, 0.5]
    @test occursin("for ", source_of(g)) && occursin("add_entry!", source_of(g)) == (name !== :mean_of_numbers)
    jax, python = string(ReactiveKernels.jax_source(g; name = :slope)), Sys.which(get(ENV, "RK_JAX_PYTHON", ""))
    python === nothing || mktempdir() do folder
        file, given = joinpath(folder, "plate.py"), join((x isa Number ? x : "jnp.array($x)" for x in (inputs..., y)), ", ")
        write(file, jax, "\nimport jax\njax.config.update('jax_enable_x64', True)\n",
            "print(*(float(v) for x in jax.tree_util.tree_leaves(slope($given)) for v in jnp.ravel(x)))\n")
        @test parse.(Float64, split(read(`$python $file`, String))) ≈ collect(Iterators.flatten(prepare(g)(inputs..., y)))
    end
end

# C++ and JAX have a product of their own and never see the loop. Their slopes are computed
# where there is a C++ compiler, and a Python with JAX by the name `RK_JAX_PYTHON`.
@testset "the way back through a small matrix, in C++ and JAX" begin
    g = gradient_kernel(Shorter.line; active = :q)
    q, X, y = [0.2, -0.3, 0.1, 0.4, -0.1], [0.25 * mod(i + 3j, 4) - 0.1 * mod(i * j, 7) for i in 1:3, j in 1:5], [0.7, -0.2, 0.5]
    right = transpose(X) * (y - X * q)
    cpp = ReactiveKernels.cpp_source(extract(g; want = :q_bar); runtime = :portable, name = :line_slope)
    jax = string(ReactiveKernels.jax_source(g; name = :line_slope))
    @test count("jnp.transpose(A) @ c", jax) == 2 && !occursin("for ", jax) && !occursin("while", jax)
    compiler, python = Sys.which("c++"), Sys.which(get(ENV, "RK_JAX_PYTHON", ""))
    compiler === nothing || with_cpp(compiler, cpp) do library
        slopes = zeros(5)
        GC.@preserve q X y slopes begin
            inputs = Ref((pointer(q), Int64(5), pointer(X), Int64(3), Int64(5), pointer(y), Int64(3)))
            outputs = Ref((pointer(slopes), Int64(5), Int64(0)))
            @test ccall(Libc.Libdl.dlsym(library, :line_slope), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, outputs) == 0
        end
        @test slopes ≈ right
    end
    python === nothing || mktempdir() do folder
        file = joinpath(folder, "line.py")
        write(file, jax, "\nimport jax\njax.config.update('jax_enable_x64', True)\n",
            "slope = line_slope(jnp.array($q), jnp.array($(collect.(eachrow(X)))), jnp.array($y))[1]\nprint(*slope.tolist())\n")
        @test parse.(Float64, split(read(`$python $file`, String))) ≈ right
    end
end

# A shader computes with 32 bits.
isdefined(@__MODULE__, :rk_wgsl_evaluate) || include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
@testset "the way back through a small matrix, in WebGPU" begin
    g = gradient_kernel(Shorter.line32; active = :q)
    q, X, y = Float32[0.2, -0.3, 0.1, 0.4, -0.1], Float32[0.25 * mod(i + 3j, 4) - 0.1 * mod(i * j, 7) for i in 1:3, j in 1:5], Float32[0.7, -0.2, 0.5]
    source = wgsl_source(g, q, X, y)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; q, X, y), 1)
        @test all(iszero, got["failures"]) && isapprox(got["q_bar"], transpose(X) * (y - X * q); rtol = 1e-5)
        @test only(got["lp"]) ≈ -sum(abs2, y - X * q) / 2 rtol = 1e-5
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end
