module JAXNamedConditionTests
# A plate cell's branch on data runs only the arm that each cell takes: `prepare_data`
# sorts the cells by the condition. A condition with a name of its own,
# `censored = y <= lo`, was not seen as data, so every cell ran both arms.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const Y = [0.5, -1.5, 2.0, -0.25, 1.0]
const LO = [0.0, -1.0, 2.5, -0.5, 1.0]
const U = [0.3, 0.2]
const CASES = NamedTuple[]
check(name, kernel, args, have; data = have[2:end]) =
    push!(CASES, (; name, kernel, args, have, data, want = :total, grad = true))

@kernel named(u::V, y::V, lo::V) = begin
    values = plate(y, lo, Ref(u)) do yi, li, u
        s = exp(u[2])
        censored = yi <= li
        censored ? log1p(-exp(-exp((li - u[1]) / s))) : -0.5 * ((yi - u[1]) / s)^2 - log(s)
    end
    total = sum(values)
    return total
end
# Names from names, single calls among them.
@kernel named_chain(u::V, y::V, lo::V) = begin
    values = plate(y, lo, Ref(u)) do yi, li, u
        gap = yi - li
        size = abs(gap)
        near = size <= 0.6
        low = gap <= 0
        near ? (low ? u[1] * exp(gap) : u[2]) : low ? sin(u[2] * size) : u[1] - gap
    end
    total = sum(values)
    return total
end
@kernel from_named_numbers(u::V, y::V, lo::V) = begin
    values = plate(y, lo, Ref(u)) do yi, li, u
        gap = yi - li
        far = abs(gap) > 0.6
        above = gap > 0
        far && above ? u[1] * yi : above ? exp(u[2] * li) : u[1] - gap
    end
    total = sum(values)
    return total
end
# The arm that a cell does not take has no value there.
@kernel guarded(u::V, y::V, lo::V) = begin
    values = plate(y, lo, Ref(u)) do yi, li, u
        gap = yi - li
        positive = gap > 0
        positive ? u[1] * log(gap) : u[2] * sqrt(-gap)
    end
    total = sum(values)
    return total
end
# Each row of the data has its own cells.
@kernel in_rows(u::V, x::Vector{V}, y::Vector{V}) = begin
    totals = plate(x, y, Ref(u)) do xs, ys, u
        terms = plate(xs, ys, Ref(u)) do xi, yi, u
            high = yi > xi
            high ? exp(u[1] * xi) : u[2] * yi
        end
        sum(terms)
    end
    total = sum(totals)
    return total
end
# Conditions that data alone do not decide.
@kernel on_a_parameter(u::V, y::V, lo::V) = begin
    values = plate(y, lo, Ref(u)) do yi, li, u
        below = yi <= li + u[1]
        below ? u[2] * yi : u[1] * li
    end
    total = sum(values)
    return total
end
# A declared type converts the value that the condition reads.
@kernel declared(u::V, y::V, lo::V) = begin
    values = plate(y, lo, Ref(u)) do yi, li, u
        rounded::Float32 = yi / 3
        same = rounded == yi / 3
        same ? u[1] : u[2]
    end
    total = sum(values)
    return total
end
for k in (:named, :named_chain, :from_named_numbers, :guarded, :on_a_parameter, :declared)
    kernel = getfield(@__MODULE__, k)
    check(string(k), kernel, (U, Y, LO), (:u, :y, :lo))
    check("$k, without data", kernel, (U, Y, LO), (:u, :y, :lo); data = ())
end
check("one arm for every cell", named, (U, Y, Y .- 1), (:u, :y, :lo))
check("in rows", in_rows, (U, [[0.5, 1.5], [2.0], Float64[]], [[1.0, 1.0], [2.5], Float64[]]), (:u, :x, :y))

@testset "named conditions give Julia's results" begin
    rk_jax_test_cases(CASES)
end

source(k; data = (:y, :lo)) = jax_source(k; have = (:u, :y, :lo), want = :total, data).text
@testset "cells are sorted by the named condition of $k" for k in (:named, :named_chain, :from_named_numbers, :guarded)
    text = source(getfield(@__MODULE__, k))
    @test occursin("values_lane_order", text)
    @test !occursin("jax.lax.cond(", model_code(last(split(text, "\ndef kernel("; limit = 2))))
end
@testset "$k is decided when the program runs" for k in (:on_a_parameter, :declared)
    @test !occursin("values_lane_order", source(getfield(@__MODULE__, k)))
end

end
