module NativeSpeedTests
# A kernel is not clearly slower than the same expression in plain Julia. One
# case for each kind of expression the stable rewrites change (log, log1p, exp,
# division, powers, square roots), of one number and of every entry, and one
# for each slow kernel found so far. Values are compared as well.
#
# Both sides run on this machine in turn, and the least of many short samples
# counts, so other work on the machine slows neither side alone. A case fails
# only if every one of several attempts finds it slower than `LIMIT` times.
using ReactiveKernels, MutatingFunctions, LogExpFunctions, Test

const LIMIT = 1.6
const SINK = Ref(0.0)
@noinline function sample(f::F, args::Vararg{Any,N}) where {F,N}
    start = time_ns()
    for _ in 1:10
        SINK[] = f(args...)
    end
    time_ns() - start
end
function ratio(f, plain, args...)
    a = b = typemax(UInt64)
    for _ in 1:60
        a = min(a, sample(f, args...))
        b = min(b, sample(plain, args...))
    end
    a / b
end
least_ratio(f, plain, args...) = begin
    r = Inf
    for _ in 1:8
        r = min(r, ratio(f, plain, args...))
        r <= LIMIT && break
    end
    r
end

const CASES = Tuple{String,Any,Any}[]
# `ex` of the numbers `s`, `t` and the vectors `x` (both signs), `y` (positive).
macro case(ex)
    k, f = gensym(:kernel), gensym(:plain)
    esc(quote
        @kernel $k(s::Float64, t::Float64, x::Vector{Float64}, y::Vector{Float64}) = begin
            r = $ex
            total::Float64 = sum(r)
            return total
        end
        $f(s, t, x, y) = sum($ex)
        push!(CASES, ($(string(ex)), $k, $f))
    end)
end
# One number beside a vector: its function runs once.
@case x ./ exp(s)
@case x ./ (3 * exp(s))
@case x ./ exp(s) .^ 2
@case x ./ sqrt(exp(s))
@case x .* exp(s) .^ -1
@case x .* inv.(exp(s))
@case x .* sqrt.(exp(s))
@case x .* (exp(s) .- 1)
@case logistic(s) .* x .+ (1 .- logistic(s)) .* y
@case x .* log.(logistic(s)) .+ y .* log1p.(.-logistic(s))
@case x .- log(1 + exp(s))
@case x .- log(exp(s) + exp(t))
# Every entry its own.
@case log.(exp.(x))
@case log1p.(exp.(x))
@case log.(1 .- exp.(.-y))
@case log.(exp.(x) .+ exp.(y))
@case y ./ exp.(x)
@case exp.(x) .- 1
@case 1 .- logistic.(x)
@case y .* (1 .- exp.(x))
@case exp.(x) .^ 2
@case sqrt.(exp.(x))
@case x ./ (2 .* exp.(y))

# Plates: a cell over matrices, and one that reads a group's entry.
@kernel plate_matrices(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    cells = plate(A, B) do a, b
        (a - b)^2
    end
    total = sum(cells)
    return total
end
function plain_matrices(A, B)
    total = 0.0
    @inbounds @simd for i in eachindex(A, B)
        total += (A[i] - B[i])^2
    end
    total
end

# A whole-number exponent.
@kernel whole_number(s::Int, x::Vector{Float64}) = begin
    r = x ./ exp(s)
    total = sum(r)
    return total
end
@kernel whole_number_plate(s::Int, x::Vector{Float64}) = begin
    scale = exp(s)
    r = plate(x) do xi
        xi / scale
    end
    total = sum(r)
    return total
end
plain_whole_number(s, x) = sum(x ./ exp(s))

@testset "a whole-number exponent" begin
    x = [sin(3i) for i in 1:1000]
    for kernel in (whole_number, whole_number_plate)
        for k in (prepare(kernel), prepare_nonallocating(kernel, 2, x))
            @test k(2, x) ≈ plain_whole_number(2, x) rtol = 1e-12
            @test least_ratio(k, plain_whole_number, 2, x) < LIMIT
        end
    end
end

# A scan whose steps divide by one scale.
@kernel scan_scale(y::Vector{Float64}, phi::Float64, u::Float64) = begin
    sigma = exp(u)
    z = scan(y; init = 0.0) do previous, yt
        r = (yt - phi * previous) / sigma
        (yt, r)
    end
    total = sum(abs2, z)
    return total
end
function plain_scan_scale(y, phi, u)
    sigma = exp(u)
    previous = total = 0.0
    for yt in y
        total += abs2((yt - phi * previous) / sigma)
        previous = yt
    end
    total
end

@testset "a scan with one scale" begin
    y = [sin(3i) for i in 1:1000]
    for k in (prepare(scan_scale), prepare_nonallocating(scan_scale, y, 0.5, 0.1))
        for u in (0.1, -3.0, 700.0, -300.0)
            @test k(y, 0.5, u) ≈ plain_scan_scale(y, 0.5, u) rtol = 1e-12
        end
        @test k(Float64[], 0.5, 0.1) == 0.0
        @test least_ratio(k, plain_scan_scale, y, 0.5, 0.1) < LIMIT
    end
end

# A scale per group: one exponential per group, not one per observation.
@kernel group_scale(y::Vector{Float64}, g::Vector{Int}, u::Vector{Float64}) = begin
    sigma = exp.(u)
    s = sigma[g]
    cells = plate(y, s) do yi, si
        -abs(yi) * si
    end
    total = sum(cells)
    return total
end
function plain_group_scale(y, g, u)
    sigma = exp.(u)
    total = 0.0
    @inbounds @simd for i in eachindex(y, g)
        total += -abs(y[i]) * sigma[g[i]]
    end
    total
end
@testset "a scale per group, $groups groups" for groups in (3, 50, 2000)
    y, u = [sin(3i) for i in 1:1000], [cos(i) / 2 for i in 1:groups]
    g = [mod1(7i, groups) for i in 1:1000]
    for k in (prepare(group_scale), prepare_nonallocating(group_scale, y, g, u))
        @test k(y, g, u) ≈ plain_group_scale(y, g, u) rtol = 1e-12
        @test least_ratio(k, plain_group_scale, y, g, u) < LIMIT
        @test_throws BoundsError k(y, fill(groups + 1, 1000), u)
    end
    k = prepare_nonallocating(group_scale, y, g, u)
    k(y, g, u)
    @test (@allocated k(y, g, u)) <= 16
end

# A law whose arguments each row reads from its group.
@kernel row_law(y::Float64, mu::Float64, s::Float64) = begin
    ls = log(s)
    return -ls - 0.5 * ((y - mu) / s)^2
end
@kernel row_location(y::Vector{Float64}, g::Vector{Int}, a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    cells = plate(y, g) do yi, gi
        row_law(yi, a[gi], s)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel row_line(y::Vector{Float64}, g::Vector{Int}, a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    cells = plate(y, g) do yi, gi
        row_law(yi, a[gi] + b[gi] * yi, s)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel row_named(y::Vector{Float64}, g::Vector{Int}, a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    mu = a[g]
    cells = plate(y, mu) do yi, mi
        row_law(yi, mi, s)
    end
    total::Float64 = sum(cells)
    return total
end
plain_law(y, mu, s, ls) = -ls - 0.5 * ((y - mu) / s)^2
function plain_rows(f::F, y, g, a, b, s) where {F}
    ls, total = log(s), 0.0
    @inbounds @simd for i in eachindex(y, g)
        total += plain_law(y[i], f(a, b, y[i], g[i]), s, ls)
    end
    total
end
plain_location(args...) = plain_rows((a, b, y, g) -> @inbounds(a[g]), args...)
plain_line(args...) = plain_rows((a, b, y, g) -> @inbounds(a[g] + b[g] * y), args...)
@testset "a law over the rows' groups: $name" for (name, spec, plain) in (
        ("location", row_location, plain_location), ("line", row_line, plain_line),
        ("location gathered first", row_named, plain_location))
    y, a, b, s = [sin(3i) for i in 1:1000], cos.(1.0:20), sin.(1.0:20), 0.7
    g = [mod1(7i, 20) for i in 1:1000]
    for k in (prepare(spec), prepare_nonallocating(spec, y, g, a, b, s))
        @test k(y, g, a, b, s) ≈ plain(y, g, a, b, s) rtol = 1e-12
        @test least_ratio(k, plain, y, g, a, b, s) < LIMIT
    end
end

@testset "a plate over matrices against a plain loop, $m rows" for (m, n) in ((100, 20), (4, 500))
    A, B = [sin(i * j) for i in 1:m, j in 1:n], [cos(i + j) for i in 1:m, j in 1:n]
    for k in (prepare(plate_matrices), prepare_nonallocating(plate_matrices, A, B))
        @test k(A, B) ≈ plain_matrices(A, B) rtol = 1e-12
        @test least_ratio(k, plain_matrices, A, B) < LIMIT
    end
end

@testset "speed against plain Julia" begin
    args = (0.3, 0.6, [sin(3i) for i in 1:1000], [1.5 + sin(5i) for i in 1:1000])
    @testset "$name" for (name, kernel, plain) in CASES
        want = plain(args...)
        for k in (prepare(kernel), prepare_nonallocating(kernel, args...))
            @test k(args...) ≈ want rtol = 1e-10
            @test least_ratio(k, plain, args...) < LIMIT
        end
    end
end
end
