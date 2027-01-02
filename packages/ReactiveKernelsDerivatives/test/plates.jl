# Plates in the gradient: each against Enzyme on the same kernel and against a
# difference quotient, prepared as usual and without allocation.

using ReactiveKernels, ReactiveKernelsDerivatives, Test
import ReactiveKernelsJS, MutatingFunctions
import ReactiveKernelsWGSL
# It loads SpecialFunctions, without which the core cannot print `logrising` to JavaScript.
import ReactiveKernelsDistributionKernels
using DifferentiationInterface: AutoEnzyme
import Enzyme
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module Plates
using ReactiveKernels
using ReactiveKernels: rk_log1pexp, _rk_logrising as logrising
using LinearAlgebra: dot
const V, M = Vector{Float64}, Matrix{Float64}

@kernel normal(q::V, y::V) = begin
    mu = q[1]
    s = exp(q[2])
    cells = plate(y) do yi
        -((yi - mu) / s)^2 / 2
    end
    lp::Float64 = sum(cells) - length(y) * q[2]
end
# Without a cell, what the cells share is divided by all the same.
@kernel divided_by_shared(q::V, y::V) = begin
    a, b = q[1], q[2]
    cells = plate(y) do yi
        t = a * b
        (yi - a) / t
    end
    lp::Float64 = sum(cells) + b
end
# `1 - p` is 0 for what stands for `p` where there is no cell.
@kernel complement(q::V, w::V, y::V) = begin
    a = q[1]
    cells = plate(y) do yi
        p = w[1]
        (yi - a) / (1 - p)
    end
    lp::Float64 = sum(cells) + a
end
@kernel linear(q::V, X::M, y::V) = begin
    s = exp(q[end])
    eta = X * q[1:end-1]
    cells = plate(y, eta) do yi, ei
        -((yi - ei) / s)^2 / 2
    end
    lp::Float64 = sum(cells) - length(y) * q[end]
end
@kernel logistic(q::V, group::Vector{Int}, x::V, k::V) = begin
    a = q[1]
    effect = q[2:end]
    cells = plate(group, x, k) do g, xi, ki
        eta = a + effect[g] * xi
        ki * eta - log1p(exp(eta))
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2
end
@kernel schools(q::V, y::V, sigma::V) = begin
    mu = q[1]
    tau = exp(q[2])
    z = q[3:end]
    cells = plate(z, y, sigma) do zi, yi, si
        -((yi - (mu + tau * zi)) / si)^2 / 2
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2 - log1p(tau^2)
end
@kernel robust(q::V, y::V) = begin
    mu = q[1]
    s = exp(q[2])
    cells = plate(y) do yi
        r = (yi - mu) / s
        -ifelse(abs(r) < 1, r^2 / 2, abs(r) - 0.5)
    end
    lp::Float64 = sum(cells) - length(y) * q[2]
end
# The loop form, with an index of an index.
@kernel looped(q::V, group::Vector{Int}, y::V) = begin
    @plate for i in eachindex(y)
        r = y[i] - q[group[i]]
        out[i] = r^2 * q[1]
    end
    lp::Float64 = sum(out)
end
# An array the gradient flows through, read at the loop's index beside others.
@kernel looped_schools(q::V, y::V, sigma::V) = begin
    mu = q[1]
    tau = exp(q[2])
    z = q[3:end]
    @plate for i in eachindex(y)
        cells[i] = -((y[i] - (mu + tau * z[i])) / sigma[i])^2 / 2
    end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2
end
# The cells are read as an array and not only summed.
@kernel cells_as_array(q::V, w::V) = begin
    cells = plate(q, w) do a, b
        a * b
    end
    lp::Float64 = sum(cells .* cells) + cells[1]
end
# Work shared by the cells, done inside them.
@kernel shared_inside(q::V, y::V) = begin
    cells = plate(y) do yi
        s = exp(q[2])
        -((yi - q[1]) / s)^2 / 2 - log(s)
    end
    lp::Float64 = sum(cells)
end
# The same in plain arithmetic, one step after the other.
@kernel shared_arithmetic(q::V, y::V) = begin
    cells = plate(y) do yi
        a = q[1] + 2
        b = a * q[2]
        c = b - a
        (yi - a) * b + c
    end
    lp::Float64 = sum(cells)
end
# Every cell has the same value, or the zipped array itself.
@kernel same_in_each(q::V, y::V) = begin
    cells = plate(y) do yi
        q[1]^2
    end
    lp::Float64 = sum(cells)
end
@kernel only_the_entry(q::V) = begin
    cells = plate(q) do a
        a
    end
    lp::Float64 = sum(cells) * q[1]
end
# One array both cell by cell and whole.
@kernel zipped_and_whole(q::V) = begin
    cells = plate(q) do a
        (a - q[1])^2
    end
    lp::Float64 = sum(cells)
end
# The branch is the same for every cell.
@kernel shared_branch(q::V, y::V, plain::Bool) = begin
    cells = plate(y) do yi
        plain ? yi * q[1] : q[2]
    end
    lp::Float64 = sum(cells)
end
# The cells are those of an array with a gradient, and what stands beside them has
# none: a number written in a side, or what stands for the cells where there are none.
@kernel literal_in_an_arm(q::V, plain::Bool) = begin
    cells = plate(q) do qi
        plain ? qi * 2 : 0.0
    end
    lp::Float64 = sum(cells)
end
@kernel impossible(q::V, valid::Bool) = begin
    cells = plate(q) do qi
        valid ? -qi^2 / 2 : -Inf
    end
    lp::Float64 = sum(cells)
end
@kernel data_in_an_arm(q::V, w::V, plain::Bool) = begin
    cells = plate(q) do qi
        plain ? qi * w[1] : qi
    end
    lp::Float64 = sum(cells)
end
@kernel same_number(q::V, w::V) = begin
    cells = plate(q) do qi
        log(w[1])
    end
    lp::Float64 = sum(cells) + q[1]
end
# A plate that no gradient flows through is kept whole. A function in its cell may read an
# array that all cells share, but not write into it: another statement may read the array
# before the plate or after it.
first_times(x, v) = x[1] * v
put_first(x, v) = (x[1] = v; v)
@kernel kept_and_reads(q::V, y::V) = begin
    x = y .* 2
    cells = plate(y) do yi
        first_times(x, yi) + yi
    end
    lp = (sum(cells) + sum(x)) * q[1]
end
@kernel kept_and_writes(q::V, y::V) = begin
    x = y .* 2
    cells = plate(y) do yi
        put_first(x, yi) + yi
    end
    lp = (sum(cells) + sum(x)) * q[1]
end
# No gradient flows through this condition, so both sides may be computed.
@kernel within(q::V, y::V) = begin
    cells = plate(y) do yi
        inside = 0 < yi < 1
        inside * yi * q[1]
    end
    lp::Float64 = sum(cells)
end
# Without cells, none of this shared work runs.
@kernel may_throw(q::V, y::V) = begin
    cells = plate(y) do yi
        yi * log(q[1]) - y[1] / q[2]
    end
    lp::Float64 = sum(cells) + q[2]
end
# The same work inside the cells and outside them.
@kernel inside_and_outside(q::V, y::V) = begin
    cells = plate(y) do yi
        yi * exp(q[1]) + log(q[2])
    end
    lp::Float64 = sum(cells) + exp(q[1]) + log(q[2])
end
# Shared work in the arm of a branch that is the same for every cell.
@kernel shared_in_an_arm(q::V, y::V, plain::Bool) = begin
    cells = plate(y) do yi
        plain ? yi * log(q[1]) : yi * q[2]
    end
    lp::Float64 = sum(cells)
end
# An array that all cells share, made inside them and read by an index of the cell.
@kernel shared_array(q::V, group, y::V) = begin
    cells = plate(group, y) do g, yi
        effect = q[2:end] .* 2
        yi * effect[g] + q[1]
    end
    lp::Float64 = sum(cells)
end
# One entry of another array, which is there only if there is a cell.
@kernel first_of_another(q::V, y::V, x::V) = begin
    @plate for i in eachindex(y)
        cells[i] = (y[i] - x[1]) * q[1]
    end
    lp::Float64 = sum(cells)
end
# A number outside the cells that is infinite for `q[2] == 0`.
@kernel infinite_outside(q::V, y::V) = begin
    w = 1 / q[2]
    cells = plate(y) do yi
        (yi - q[1]) * w
    end
    lp::Float64 = sum(cells)
end
# Both plates use the same reciprocal. They can have different lengths.
@kernel two_plates(q::V, x::V, y::V) = begin
    w = 1 / q[2]
    first = plate(x) do xi
        (xi - q[1]) * w
    end
    second = plate(y) do yi
        (yi + q[1]) * w
    end
    lp::Float64 = sum(first) + sum(second)
end
@kernel subtract_sums(q::V, x::V, y::V) = begin
    w = 1 / q[2]
    lp::Float64 = sum((x .- q[1]) .* w) - sum((y .+ q[1]) .* w)
end
@kernel also_outside(q::V, x::V, y::V) = begin
    w = 1 / q[2]
    lp::Float64 = sum((x .- q[1]) .* w) + sum((y .+ q[1]) .* w) + w
end
@kernel scalar_sums(q::V, x::V, y::V) = begin
    w = 1 / q[2]
    lp::Float64 = w * sum(x) + w * sum(y)
end
# One array of a single entry next to one of five.
@kernel one_beside_many(q::V, y::V, x::V) = begin
    cells = plate(y, x) do yi, xi
        (yi - q[1])^2
    end
    lp::Float64 = sum(cells)
end
# A whole array beside a cell's number must not be read entry by entry.
@kernel whole_array(q::V, y::V) = begin
    cells = plate(y) do yi
        evalpoly(yi, q)
    end
    lp::Float64 = sum(cells)
end
# The weights keep the cells' cotangents apart.
@kernel weighted(q::V, y::V, w::V) = begin
    cells = plate(y) do yi
        (yi - q[1])^2
    end
    lp::Float64 = sum(cells .* w)
end
# A plate of data alone, beside the one the gradient flows through.
@kernel data_plate(q::V, y::V) = begin
    scaled = plate(y) do yi
        log(abs(yi)) / 2
    end
    cells = plate(scaled) do si
        si * q[1]
    end
    lp::Float64 = sum(cells)
end
# The same with a branch of each cell that may not run for every cell: the plate
# is called as it is. Julia infers its result as a `Vector` and no more.
@kernel lazy_data_plate(q::V, y::V) = begin
    logs = plate(y) do yi
        yi > 0 ? log(yi) : 0.0
    end
    cells = plate(logs) do li
        li * q[1]
    end
    lp::Float64 = sum(cells)
end
# A plate that no gradient flows through, with a declared result, and one where a
# tuple decides how many cells there are.
@kernel declared_data_plate(q::V, y::V) = begin
    logs::Vector{Float32} = plate(y) do yi
        log(yi)
    end
    lp::Float64 = q[1] * sum(logs)
end
@kernel data_plate_with_a_tuple(q::V, y::V, t::NTuple{3,Float64}) = begin
    logs = plate(y, t) do yi, ti
        yi > 0 ? log(yi) + ti : ti
    end
    lp::Float64 = sum(q .* logs)
end
# Calls of a rule that ReactiveKernels owns: for each cell, and one all cells share.
@kernel owned_rule(q::V, y::V) = begin
    cells = plate(y) do yi
        eta = q[1] + q[2] * yi
        yi * eta - rk_log1pexp(eta) + yi * rk_log1pexp(q[2])
    end
    lp::Float64 = sum(cells)
end
@kernel owned_rule_of_two(q::V, k::Vector{Int}, y::V) = begin
    cells = plate(y, k) do yi, ki
        logrising(1 + q[1]^2 * yi^2, ki) * q[2]
    end
    lp::Float64 = sum(cells)
end
# The rule gives two numbers for each `k`, and the cells share them.
@kernel shared_rule_of_two(q::V, k::Vector{Int}, y::V) = begin
    cells = plate(y) do yi
        yi * sum(logrising.(1 + q[1]^2, k)) * q[2]
    end
    lp::Float64 = sum(cells)
end
@kernel owned_rule_of_all(q::V, k::Vector{Int}, y::V) = begin
    cells = plate(y) do yi
        sum(logrising(1 + q[1]^2 * yi^2, k))
    end
    lp::Float64 = sum(cells)
end
# `exp` inside the cells of a number from outside the plate, and of a constant.
@kernel outer_log_scale(q::V, y::V) = begin
    t = q[2]
    cells = plate(y) do yi
        (yi - q[1]) * exp(t)
    end
    lp::Float64 = sum(cells)
end
@kernel constant_scale(q::V, y::V) = begin
    cells = plate(y) do yi
        (yi - q[1]) * exp(800.0)
    end
    lp::Float64 = sum(cells)
end
# Cells that give an array all of them share.
@kernel array_in_each(q::V, y::V) = begin
    cells = plate(y) do yi
        q
    end
    lp::Float64 = dot(cells, cells)
end
@kernel doubled_in_each(q::V, y::V) = begin
    cells = plate(y) do yi
        q .* 2
    end
    lp::Float64 = dot(cells, cells)
end
@kernel array_in_one(q::V, y::Float64) = begin
    cell = plate(y) do yi
        q .* yi
    end
    lp::Float64 = sum(cell)
end
@kernel always_throws(q::V, y::V) = begin
    cells = plate(y) do yi
        s = throw(DomainError(1.0, "never"))
        yi * q[1] + s
    end
    lp::Float64 = sum(cells)
end
# A branch that hands on an array from outside, which goes elsewhere as well.
@kernel handed_on(x::V, u::V, flag::Bool) = begin
    z = flag ? x : 2 .* x
    lp::Float64 = sum(exp.(z .+ u))
end
@kernel handed_on_forward(x::V, u::V, d::V, flag::Bool) = begin
    t = 2 .* d
    z = flag ? t : exp.(d)
    lp::Float64 = sum(x .* z) + sum(u .* t)
end
@kernel counts(q::V, k) = begin
    cells = plate(k) do ki
        ki * ki * q[1]
    end
    lp::Float64 = sum(cells)
end
@kernel unmatched(q::V, y::V, z::V) = begin
    cells = plate(y, z) do yi, zi
        yi * q[1]
    end
    lp::Float64 = sum(cells)
end

module Single
using ReactiveKernels
@kernel normal(q::Vector{Float32}, y::Vector{Float32}) = begin
    cells = plate(y) do yi
        -((yi - q[1]) / exp(q[2]))^2 / 2
    end
    lp::Float32 = sum(cells)
end
@kernel groups(q::Vector{Float32}, group::Vector{Int}, x::Vector{Float32}, k::Vector{Float32}) = begin
    effect = q[2:end]
    @plate for i in eachindex(k)
        eta = q[1] + effect[group[i]] * x[i]
        cells[i] = k[i] * eta - log1p(exp(eta))
    end
    lp::Float32 = sum(cells)
end
end
end # module

toy(n, a) = [sin(a * i) + cos(1.7i) / 2 for i in 1:n]
gradient(kernel; kw...) = gradient_kernel(kernel; active = :q, kw...)
function quotient(kernel, q, data...)
    f = prepare(extract(kernel; want = :lp))
    map(CartesianIndices(q)) do i
        h = cbrt(eps(eltype(q)))
        up, down = copy(q), copy(q)
        up[i] += h
        down[i] -= h
        (f(up, data...) - f(down, data...)) / (up[i] - down[i])
    end
end
bytes_of(f, args) = kept_bytes(f, args...)

const NODE = ReactiveKernelsJS.default_node() !== nothing
# JavaScript has no `Float32` inputs.
function check(kernel, q, data...; name, tolerance = 1e-10, js = NODE, steps = 1e-5, kw...)
    T = eltype(q)
    g = gradient(kernel; kw...)
    value, slopes = prepare(g)(q, data...)
    reference, expected = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(q, data...)
    same(a, b) = isapprox(a, b; rtol = tolerance, atol = tolerance)
    @testset "$name" begin
        @test same(value, reference)
        @test same(slopes, expected)
        @test isapprox(slopes, quotient(kernel, q, data...); rtol = steps, atol = steps)
        @test (typeof(value), typeof(slopes)) == (T, typeof(q))
        fixed = prepare_nonallocating(g, q, data...)
        value, slopes = fixed(q, data...)
        @test same(value, reference) && same(slopes, expected)
        bytes_of(fixed, (q, data...))
        @test bytes_of(fixed, (q, data...)) == 0
        if js
            value, slopes = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, data...)])).value
            @test same(value, reference) && same(slopes, expected)
        end
    end
end

@testset "plates against Enzyme, a quotient and JavaScript" begin
    y = toy(7, 0.7)
    group = [1, 3, 3, 1, 2, 3, 1]
    check(Plates.normal, [0.3, -0.2], y; name = "normal")
    check(Plates.linear, [0.2, -0.4, 0.1], [sin(0.3i * j) for i in 1:7, j in 1:2], y; name = "linear")
    check(Plates.logistic, toy(5, 0.4), group, y, Float64.(isodd.(1:7)); name = "logistic")
    check(Plates.schools, toy(9, 0.4), y, 1 .+ abs.(toy(7, 0.2)); name = "schools")
    check(Plates.robust, [0.3, -0.2], y; name = "robust")
    check(Plates.looped, toy(3, 0.4), group, y; name = "`@plate for`, repeated indices")
    check(Plates.looped_schools, toy(9, 0.4), y, 1 .+ abs.(toy(7, 0.2)); name = "`@plate for`, an array with a gradient")
    # The index of a group can be any whole number. JavaScript has inputs of `Int64` only.
    for K in (Int64, Int32, UInt8)
        check(Plates.shared_array, toy(4, 0.4), K.(group), y; name = "a shared array read by $K",
            types = (; group = Vector{K}), js = NODE && K === Int64)
    end
    check(Plates.cells_as_array, toy(7, 0.4), y; name = "cells read as an array")
    check(Plates.complement, [0.3], [0.4], y; name = "a shared number taken from 1")
    check(Plates.shared_inside, [0.3, -0.2], y; name = "shared work inside the cells")
    check(Plates.outer_log_scale, [0.3, -0.2], y; name = "`exp` of a number from outside")
    check(Plates.owned_rule, [0.3, -0.2], y; name = "an owned rule in the cells")
    check(Plates.owned_rule_of_two, [0.3, -0.2], [3, 1, 0, 2, 5, 1, 4], y; name = "an owned rule of two numbers")
    check(Plates.shared_rule_of_two, [0.3, -0.2], [3, 1, 0, 2, 5, 1, 4], y; name = "an owned rule that the cells share")
    check(Plates.shared_arithmetic, [0.3, -0.2], y; name = "shared arithmetic inside the cells")
    check(Plates.same_in_each, [0.3, -0.2], y; name = "one value for all cells")
    check(Plates.only_the_entry, toy(4, 0.4); name = "the entry itself")
    check(Plates.zipped_and_whole, toy(4, 0.4); name = "zipped and captured")
    check(Plates.shared_branch, [0.3, -0.2], y, true; name = "a shared branch, first side")
    check(Plates.shared_branch, [0.3, -0.2], y, false; name = "a shared branch, second side")
    for plain in (true, false)
        side = plain ? "first side" : "second side"
        check(Plates.literal_in_an_arm, toy(4, 0.4), plain; name = "a number in an arm, $side")
        check(Plates.data_in_an_arm, toy(4, 0.4), [0.7, 0.2], plain; name = "data in an arm, $side")
    end
    check(Plates.impossible, toy(4, 0.4), true; name = "`-Inf` in an arm")
    check(Plates.same_number, toy(4, 0.4), [0.7]; name = "one number without a gradient for all cells")
    check(Plates.shared_in_an_arm, [0.3, -0.2], y, true; name = "shared work in an arm, first side")
    check(Plates.shared_in_an_arm, [0.3, -0.2], y, false; name = "shared work in an arm, second side")
    check(Plates.first_of_another, [0.3], y, [0.4]; name = "the first entry of another array")
    check(Plates.kept_and_reads, [0.3, -0.2], y; name = "cells without a gradient that read a shared array")
    check(Plates.within, [0.3, -0.2], y; name = "a condition without a gradient")
    check(Plates.may_throw, [0.3, -0.2], y; name = "shared work that may throw")
    check(Plates.inside_and_outside, [0.3, 0.7], y; name = "the same work inside and outside")
    check(Plates.weighted, [0.3, -0.2], y, toy(7, 0.1); name = "weighted cells")
    check(Plates.data_plate, [0.3, -0.2], y; name = "a plate of data alone")
    check(Plates.lazy_data_plate, [0.3], y; name = "a plate of data with a branch in each cell")
    check(Plates.declared_data_plate, [0.3], abs.(y) .+ 1; name = "a plate of data with a declared type", tolerance = 1e-6, js = false)
    # One cell.
    check(Plates.array_in_one, [0.3, -0.2], 2.0; name = "an array from the only cell", js = false)
    check(Plates.normal, [0.3, -0.2], [0.4]; name = "normal, one cell")
    check(Plates.logistic, toy(2, 0.4), [1], [0.3], [1.0]; name = "logistic, one cell")
    check(Plates.Single.normal, [0.3f0, -0.2f0], Float32.(y); name = "Float32", tolerance = 1.0f-5, js = false, steps = 1e-3)
    check(Plates.Single.groups, Float32.(toy(4, 0.4)), group, Float32.(y), Float32.(isodd.(1:7));
        name = "Float32, repeated indices", tolerance = 1.0f-5, js = false, steps = 1e-2)
end

# A shader computes with 32 bits.
isdefined(@__MODULE__, :rk_wgsl_evaluate) || include(joinpath(pkgdir(ReactiveKernelsWGSL), "test", "wgsl_chrome.jl"))
# Julia takes scratch space for a comparison of 256 entries or more under a dot, which
# the seven cells above do not show.
bytes_of_many(kernel, q, data...) = let f = prepare_nonallocating(gradient(kernel), q, data...)
    f(q, data...)
    bytes_of(f, (q, data...))
    bytes_of(f, (q, data...))
end
@testset "a thousand cells without allocation" begin
    y, q, group = toy(1000, 0.7), [0.3, -0.2], [1 + i % 3 for i in 1:1000]
    for kernel in (:normal, :robust, :owned_rule, :within, :shared_inside, :may_throw, :data_plate)
        @test bytes_of_many(getglobal(Plates, kernel), q, y) == 0
    end
    @test bytes_of_many(Plates.lazy_data_plate, [0.3], y) == 0
    @test bytes_of_many(Plates.weighted, q, y, toy(1000, 0.1)) == 0
    @test bytes_of_many(Plates.looped, toy(3, 0.4), group, y) == 0
    @test bytes_of_many(Plates.logistic, toy(5, 0.4), group, y, Float64.(isodd.(1:1000))) == 0
    @test bytes_of_many(Plates.owned_rule_of_two, q, [i % 6 for i in 1:1000], y) == 0
end

check_webgpu(name, kernel, q, data...) = @testset "a plate in WebGPU: $name" begin
    g = gradient(kernel)
    source = wgsl_source(g, q, data...)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, NamedTuple{Tuple(g.have_names)}((q, data...)), 1)
        value, slopes = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(q, data...)
        @test all(iszero, got["failures"])
        @test isapprox(only(got["lp"]), value; rtol = 1e-4) && isapprox(got["q_bar"], slopes; rtol = 1e-4)
    else
        @warn "no Chrome with WebGPU: the shader was printed and did not run"
        @test_broken false
    end
end

check_webgpu("normal", Plates.Single.normal, [0.3f0, -0.2f0], Float32.(toy(7, 0.7)))
check_webgpu("`@plate for`, repeated indices", Plates.Single.groups, Float32.(toy(4, 0.4)),
    [1, 3, 3, 1, 2, 3, 1], Float32.(toy(7, 0.7)), Float32.(isodd.(1:7)))

@testset "two sums sharing a reciprocal" begin
    z, a, b = Float64[], [0.3, 0.0], [0.5, 2.0]
    function both_modes(kernel)
        g = gradient(kernel)
        args = (b, [1.0, 3.0], [1.0])
        fixed = prepare_nonallocating(g, args...)
        fixed(args...)
        bytes_of(fixed, args)
        @test bytes_of(fixed, args) == 0
        prepare(g), fixed
    end
    for f in both_modes(Plates.two_plates)
        @test f(a, z, z) == (0.0, [0.0, 0.0])
        @test f(b, [1.0, 3.0], [1.0]) == (2.25, [-0.5, -1.125])
        @test f(b, [1.0], z) == (0.25, [-0.5, -0.125])
        @test f(b, z, [1.0]) == (0.75, [0.5, -0.375])
        @test f(a, [1.0], z) == (Inf, [-Inf, -Inf])
        @test f(a, z, [1.0]) == (Inf, [Inf, -Inf])
        # The residuals cancel. This zero comes from two entries.
        value, slopes = f([0.5, 0.0], [-0.5], [0.5])
        @test isnan(value) && all(isnan, slopes)
        @test f(a, z, z) == (0.0, [0.0, 0.0])
    end
    for f in both_modes(Plates.subtract_sums)
        @test f(a, z, z) == (0.0, [0.0, 0.0])
        @test f(b, [1.0, 3.0], [1.0]) == (0.75, [-1.5, -0.375])
    end
    for f in both_modes(Plates.also_outside)
        @test f(a, z, z) == (Inf, [0.0, -Inf])
    end
    for f in both_modes(Plates.scalar_sums)
        # Here the author multiplies the reciprocal by two scalar zeros.
        value, slopes = f(a, z, z)
        @test isnan(value) && isnan(slopes[2])
    end
end

@testset "plates at the edges" begin
    call(kernel, args...; kw...) = prepare(gradient(kernel; kw...))(args...)
    # No cells: the sum is zero and so is its part of the gradient.
    @test call(Plates.normal, [0.3, -0.2], Float64[]) == (0.0, [0.0, 0.0])
    @test call(Plates.logistic, [0.3, -0.2], Int[], Float64[], Float64[]) == (-(0.3^2 + 0.2^2) / 2, [-0.3, 0.2])
    @test call(Plates.same_in_each, [0.3, -0.2], Float64[]) == (0.0, [0.0, 0.0])
    # Without cells the cell's shared work does not run: `log(0)`, `log(-1)`
    # and `y[1]` give neither a `NaN` nor an error.
    for q in ([0.0, 0.0], [-1.0, 0.0], [Inf, 1.0])
        @test call(Plates.may_throw, q, Float64[]) == (q[2], [0.0, 1.0])
    end
    # Nor does it in the arm of a branch, as an array, or read from another array.
    for q in ([0.0, 0.0], [-1.0, 0.0], [Inf, 1.0]), plain in (true, false)
        @test call(Plates.shared_in_an_arm, q, Float64[], plain) == (0.0, [0.0, 0.0])
    end
    @test call(Plates.shared_branch, [Inf, NaN], Float64[], true) == (0.0, [0.0, 0.0])
    # The cells are those of `q` itself, and `w[1]` is not there.
    for plain in (true, false)
        @test call(Plates.literal_in_an_arm, Float64[], plain) == (0.0, Float64[])
        @test call(Plates.data_in_an_arm, Float64[], Float64[], plain) == (0.0, Float64[])
    end
    @test call(Plates.impossible, [0.3, -0.2], false) == (-Inf, [0.0, 0.0])
    @test call(Plates.shared_array, [Inf, 1.0], Int[], Float64[]; types = (; group = Vector{Int})) == (0.0, [0.0, 0.0])
    @test call(Plates.owned_rule, [0.3, Inf], Float64[]) == (0.0, [0.0, 0.0])
    @test call(Plates.outer_log_scale, [0.3, 800.0], Float64[]) == (0.0, [0.0, 0.0])
    @test call(Plates.constant_scale, [0.3], Float64[]) == (0.0, [0.0])
    @test call(Plates.divided_by_shared, [0.3, 0.7], Float64[]) == (0.7, [0.0, 1.0])
    @test call(Plates.complement, [0.3], Float64[], Float64[]) == (0.3, [1.0])
    @test call(Plates.first_of_another, [0.3], Float64[], Float64[]) == (0.0, [0.0])
    @test_throws BoundsError call(Plates.first_of_another, [0.3], [1.0], Float64[])
    # Then `q` need not have the entries either that the cells would read.
    @test call(Plates.first_of_another, Float64[], Float64[], Float64[]) == (0.0, Float64[])
    @test call(Plates.shared_in_an_arm, Float64[], Float64[], true) == (0.0, Float64[])
    @test call(Plates.looped, [0.3], Int[], Float64[]) == (0.0, [0.0])
    @test call(Plates.looped_schools, [0.3, -0.2], Float64[], Float64[]) == (-(0.3^2 + 0.2^2) / 2, [-0.3, 0.2])
    # The way back does not multiply `-Inf` by the number of cells, 0 (`unless_empty`).
    @test call(Plates.infinite_outside, [0.3, 0.0], Float64[]) == (0.0, [0.0, 0.0])
    # What the kernel computes outside the cells as well still counts there.
    value, slopes = call(Plates.inside_and_outside, [0.3, 0.7], Float64[])
    @test value ≈ exp(0.3) + log(0.7) && slopes ≈ [exp(0.3), 1 / 0.7]
    @test call(Plates.same_in_each, [Inf, 0.0], Float64[]) == (0.0, [0.0, 0.0])
    reference = ad_value_and_gradient_kernel(Plates.may_throw, AutoEnzyme(); active = :q, want = :lp)
    @test reference([0.0, 0.0], Float64[]) == (0.0, [0.0, 1.0])
    # `NaN` in the data reaches the value and the gradient.
    value, slopes = call(Plates.normal, [0.3, -0.2], [0.1, NaN])
    @test isnan(value) && all(isnan, slopes)
    # Whole numbers wrap around when they get too large, as the kernel itself
    # multiplies them; what the gradient adds up must not.
    for K in (UInt8, Int32, Int64)
        k = K[3, 7, 15]
        many = repeat(k, 100)
        @test call(Plates.counts, [0.5], many; types = (; k = Vector{K}))[2] == [100 * 283.0]
    end
    # Arrays of different lengths, also when they meet in no step of the cell.
    @test_throws DimensionMismatch call(Plates.unmatched, [0.5], [1.0, 2.0], [1.0, 2.0, 3.0])
    @test_throws DimensionMismatch call(Plates.unmatched, [0.5], [1.0, 2.0], [1.0])
    @test_throws DimensionMismatch call(Plates.one_beside_many, [0.5], [1.0], [1.0, 2.0, 3.0, 4.0, 5.0])
    # Three cells, though the array has one entry.
    @test call(Plates.data_plate_with_a_tuple, [1.0, 2.0, 3.0], [2.0], (1.0, 2.0, 3.0))[2] ≈ log(2) .+ [1, 2, 3]
    @test_throws DimensionMismatch call(Plates.data_plate_with_a_tuple, [1.0], [2.0], (1.0, 2.0, 3.0))
    # `dot(cells, cells)` counts `q` once for each cell; one entry for each cell would not.
    @test prepare(Plates.array_in_each)([0.1, 0.2], [1.0, 2.0]) ≈ 2 * 0.05
    for kernel in (Plates.array_in_each, Plates.doubled_in_each)
        @test_throws "`cells`: a plate whose cells give a Vector{Float64}" gradient(kernel)
    end
    @test_throws "`logrising` of a Vector{Int64} in the cell of a plate" gradient(Plates.owned_rule_of_all)
    @test_throws "`cells` writes into an array it is given" gradient(Plates.kept_and_writes)
    @test_throws GradientError gradient(Plates.always_throws)
    # `evalpoly` runs over the coefficients in a loop.
    @test_throws "a loop in the cell of a plate" gradient(Plates.whole_array)
    @test_throws BoundsError call(Plates.logistic, [0.3, -0.2], [2], [1.0], [1.0])
end

# All work that the cells share stands in one branch, there and on the way back:
# a branch between the elementwise steps would split their loop.
@testset "one branch for what the cells share" begin
    for kernel in (Plates.shared_inside, Plates.shared_arithmetic, Plates.owned_rule, Plates.owned_rule_of_two,
            Plates.shared_rule_of_two)
        source = join((string(r.source) for r in plan(gradient(kernel)).recipes), "\n")
        @test count(r"\bif\b", source) == 2
    end
end

# Who writes into one gradient must not change the other.
@testset "each gradient is an array of its own" begin
    x, u, d = [0.1, 0.2], [0.3, -0.4], [0.5, 0.6]
    for flag in (true, false)
        z = flag ? x : 2x
        value, x_bar, u_bar = prepare(gradient_kernel(Plates.handed_on; active = (:x, :u)))(x, u, flag)
        @test value ≈ sum(exp.(z .+ u)) && u_bar ≈ exp.(z .+ u) && x_bar ≈ (flag ? 1 : 2) .* u_bar
        @test x_bar !== u_bar
        value, x_bar, u_bar = prepare(gradient_kernel(Plates.handed_on_forward; active = (:x, :u)))(x, u, d, flag)
        @test x_bar ≈ (flag ? 2d : exp.(d)) && u_bar ≈ 2d
        @test x_bar !== u_bar
    end
end

include("loop_sums.jl")
include("plates_loop.jl")
include("hidden_loops.jl")
