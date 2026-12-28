# Programs that mix `Float32` values with `Float64` numbers. Julia computes `0.1 * y` of a `Float32` y
# as a `Float64`; JAX and NumPy give a Python number the type of the array beside it. The cases compare
# to 1e-10, which a product rounded to single precision misses by a factor of 100.
using ReactiveKernels, Test
isdefined(@__MODULE__, :rk_jax_test_cases) || include("jax_python.jl")

module MixedFloats
using ReactiveKernels
const Singles = Vector{Float32}
const CASES = NamedTuple[]
function twice_pi(v)
    c::Float64 = pi
    return c * v
end
const X = Float32[0.3, 1.7, 0.1, 2.6]
# Each program with `x` as an argument, and with `x` as data, which `prepare_data` reads in NumPy.
macro case(name, ex)
    esc(quote
        k = @kernel $(gensym(:mixed))(a::Float64, x::Singles) = begin
            total = $ex
            return total
        end
        for data in ((), (:x,))
            push!(CASES, (; name = $name * (isempty(data) ? "" : ", x is data"), kernel = k, args = (0.7, X),
                          have = (:a, :x), data, want = :total, grad = true))
        end
    end)
end
@case "literal times entry" a * (0.1 * x[1])
@case "input times entry" a * x[1]
@case "sum of a literal" sum(0.1 .+ x) * a
@case "broadcast product" a + sum(0.1 .* x)
@case "input over vector" sum(a ./ x)
@case "vector over literal" sum(x ./ 3.0) + a
@case "scalar over literal" a * (x[1] / 3.0)
@case "literal minus" (1.1 - x[1]) * a
@case "three factors" a + x[1] * x[2] * 0.1
@case "three factors, literal first" a + 0.1 * x[1] * x[2]
@case "whole literal" a * sum(2.0 .* x .* x)
@case "power" a * x[2] ^ 0.3
@case "square" a * x[2] ^ 2.0
@case "powers" a * sum(x .^ 1.5)
@case "literal base" a * 1.3 ^ x[1]
@case "comparison" x[3] > 0.1 ? a : 2a
@case "equal" x[3] == 0.1 ? a : 3a
@case "maximum" max(x[1], 0.1) * max(x[3], 0.2) * a
@case "clamped" sum(clamp.(x, 0.15, 2.2)) * a
@case "sum from a number" sum(x; init = 0.1) * a
@case "sum from the input" sum(x; init = a)
@case "product from a number" prod(x; init = 0.1) * a
@case "mapped sum from a number" sum(v -> v * v, x; init = 0.1) * a
@case "generator from a number" sum(v * v for v in x; init = 0.1) * a
# In single precision the order of the terms shows in the last digit; these sums are exact.
@case "sum from a single" sum(floor.(4 .* x); init = 0.5f0) * a
@case "muladd" muladd(0.1, x[1], x[2]) * a
@case "fma" fma(0.1, x[1], x[2]) * a
@case "remainder" a * (rem(x[2], 0.4) + mod(x[2], 0.3))
@case "hypot" a * (hypot(x[1], 0.4) + atan(x[1], 0.2))
@case "integer" 3 * x[1] + a
@case "single alone" a * (sum(x .* x) + x[1] / 3)
@case "exp of a product" a * sum(exp.(0.1 .* x))
@case "a constant" a * (2.5 * x[1] + log(2.0) * x[2])
@case "negative literal" a * (-0.1 * x[1])
@case "comprehension" a * sum([0.1 * v for v in x])
@case "generator" a * sum(0.1 * v for v in x)
# `pi * x` of a `Float32` x is a `Float32`, `2pi * x` a `Float64`.
@case "pi" a * (pi * x[1] + 2pi * x[2])
@case "pi over a vector" a * sum(pi .* x)
@case "pi, then a literal" a * (pi * x[1] * 0.1)
@case "pi after a literal" a * (0.1 * pi * x[1])
@case "e" a * (x[1] * ℯ + x[2] / π)
@case "pi as a number" a * (Float64(pi) * x[1] + float(pi) * x[2])
@case "pi in a declared local" a * twice_pi(x[1])
@case "pi, compared" x[2] < pi ? a : 2a
@case "pi beside the input" a * pi + x[1]
@case "the type of pi" (pi isa Float64 ? a : 2a) + (Float64(pi) isa Float64 ? 0.1 : 0.2) * x[1]

# Keep pi distinct from Float64(pi) when the same helper sees both in
# one module. The factor and the product each round in single precision.
@traceable scale_by(c, v) = c * v
@traceable scale_by_keyword(v; c = pi) = c * v
@traceable scale_by_default(v, c = pi) = c * v
@traceable by_default(x) = scale_by_default(x[2]) + scale_by_default(x[1], 2f0)
@traceable by_count(x) = x[1] + count(q -> q > 0, x)
@traceable by_integer(x) = begin v = [9, 2]; v[1] + x[1] end
@traceable by_init(x) = begin
    c = 2f0
    sum(c * q for q in x; init = (c = 3.1; 1.0)) + c
end
@traceable by_argument(x) = scale_by(pi, x[1]) + scale_by(Float64(pi), x[1])
@traceable by_keyword(x) = scale_by_keyword(x[1]; c = pi) + scale_by_keyword(x[1]; c = Float64(pi))
@traceable by_field(x) = begin t = (pi, 1.0f0); t[1] * x[1] end
@traceable by_vector(x) = begin v = [pi, 1.0f0]; v[1] * x[1] end
for f in (:by_argument, :by_keyword, :by_field, :by_vector, :by_default, :by_count, :by_integer, :by_init)
    k = @eval @kernel $(Symbol(:mixed_, f))(a::Float64, x::Singles) = begin
        s = $f(x)
        total = a * s
        return total
    end
    for data in ((), (:x,))
        push!(CASES, (; name = "$f, $data", kernel = k, args = (0.7, X),
                      have = (:a, :x), data, want = :total, grad = true))
    end
end

# A value that changes from `Float32` to `Float64` in a loop or in one arm of a branch: JAX refuses
# two types there.
@traceable function halved(x)
    s = x[1]
    for i in eachindex(x)
        s = 0.55 * s
    end
    s
end
@traceable function added(x)
    s = 0.0f0
    for i in eachindex(x)
        s += 0.1 * x[i]
    end
    s
end
@traceable function stored(x, y)
    y = copy(y)
    for i in eachindex(x)
        y[i] = 0.1 * x[i]
    end
    y
end
@traceable function recurrence(x)
    y = copy(x)
    for i in 2:length(x)
        y[i] = 0.3 * y[i-1] + x[i]
    end
    y
end
@traceable function stopped(x)
    s = x[1]
    for i in eachindex(x)
        s > 2.0 && break
        s = 1.3 * s + x[i]
    end
    s
end
@traceable function grown(x)
    s = x[1]
    while s < 5.0
        s = 1.3 * s + 0.1
    end
    s
end
scaled(v) = v > 0.2 ? 0.1 * v : v
@case "carried from a single" a * halved(x)
@case "summed from a single zero" a * added(x)
@case "stored in singles" a * sum(stored(x, x))
@case "stored in doubles" a * sum(stored(x, zeros(length(x))))
@case "recurrence in singles" a * sum(recurrence(x))
@case "early exit" a * stopped(x)
@case "while" a * grown(x)
@case "branches" a * (scaled(x[1]) + scaled(x[3]))
@case "mapped branches" a * sum(scaled.(x))
@case "cumulative sum" a * sum(cumsum(0.1 .* x))
@kernel scanned(a::Float64, x::Singles) = begin
    states = scan(x; init = 0.0) do s, v
        n = 0.3 * s + v
        (n, n)
    end
    total = a * sum(states)
    return total
end
@kernel planted(a::Float64, x::Singles) = begin
    cells = plate(x, Ref(a)) do v, a
        a * (0.1 * v) + 1
    end
    total = sum(cells)
    return total
end
for (name, kernel) in (("scan", scanned), ("plate", planted)), data in ((), (:x,))
    push!(CASES, (; name = name * (isempty(data) ? "" : ", x is data"), kernel, args = (0.7, X), have = (:a, :x),
                  data, want = :total, grad = true))
end
end

@testset "a Float64 number beside a Float32 value" begin
    rk_jax_test_cases(MixedFloats.CASES)
end

@traceable filled_constant(x) = fill(pi, 2)[1] * x[1]
@traceable single_constant(x) = [pi][1] * x[1]
@traceable starting_constant(x) = sum(q for q in x; init = pi)
@traceable chosen_constant(x) = ifelse(x[1] > 0, pi, 1.0) * x[1]
@traceable swapped_constant(x) = begin
    a, b = pi, x[1]
    for i in 1:2
        a, b = b, a
    end
    a * b
end
@traceable carried_constant(x) = begin
    t = (; c = pi, s = 0f0)
    for i in 1:3
        t = (; t.c, s = t.s + t.c * x[i])
    end
    t.s
end
@testset "irrational constants that lose their type" begin
    for f in (:filled_constant, :single_constant, :starting_constant, :chosen_constant, :swapped_constant)
        k = @eval @kernel $(Symbol(:mixed_, f))(a::Float64, x::Vector{Float32}) = begin
            s = $f(x)
            total = a * s
            return total
        end
        for data in ((), (:x,))
            @test_throws JAXEmissionError jax_source(k; have = (:a, :x), want = :total, data)
        end
    end
    k = @kernel mixed_carried(a::Float64, x::Vector{Float32}) = begin
        s = carried_constant(x)
        total = a * s
        return total
    end
    @test_throws JAXEmissionError jax_source(k; have = (:a, :x), want = :total)
    rk_jax_test_cases([(; name = "pi in a record on the host", kernel = k, args = (0.7, MixedFloats.X),
                        have = (:a, :x), data = (:x,), want = :total, grad = true)])
end

mixed_doubles = @kernel mixed_doubles(a::Float64, y::Vector{Float64}, n::Int) = begin
    total = a * sum(0.1 .* y .^ 1.5) + sum(y; init = 0.1) + 2pi * y[n] + pi * a + sum(0.1 * v for v in y; init = a)
    return total
end
mixed_singles = @kernel mixed_singles(a::Float64, y::Vector{Float64}) = begin
    total = 0.1 * a + sum(0.1 .* y) + pi * y[1]
    return total
end
@testset "other programs keep their literals" begin
    for data in ((), (:y, :n))
        text = string(jax_source(mixed_doubles; have = (:a, :y, :n), want = :total, data))
        @test !occursin(r"(?:jnp|np)\.float64\(", text)
        @test !occursin("dtype=jnp.float64)) ", text)
    end
    # Without JAX's 64-bit mode a module's own numbers are single, literals too.
    text = string(jax_source(mixed_singles; have = (:a, :y), want = :total, float_type = Float32))
    @test !occursin("float64", text)
end
