# Work in FlatPPL text that must not grow with the number of steps or rows.
module FlatPPLWorkTests

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
import LinearAlgebra, LogExpFunctions, SpecialFunctions
using ReactiveKernels: @kernel, plate, scan

include("flatppl_target.jl")

const V = Vector{Float64}
emit(k, inputs) = RK.flatppl_source(k, inputs; want = :y)
native(k, inputs) = RK.prepare(k; want = :y)(values(inputs)...)

# An autoregression, whose sum reads lags 1 to `length(phi)`.
@kernel lags(phi::V, x::V, past::V) = begin
    p = length(phi)
    y = scan(x, eachindex(x); init = 0.0, history = past) do c, e, t, earlier
        z = e + sum(phi[k] * earlier[p+t-k] for k in 1:p; init = 0.0)
        (c, z)
    end
end
# A sum over the lags there are, with fewer start values than weights.
@kernel available(w::V, x::V, past::V) = begin
    h, g = length(past), length(w)
    y = scan(x, eachindex(x); init = 0.0, history = past) do c, e, t, earlier
        z = e * (0.1 + sum(w[s] * sqrt(earlier[h+t-s]) for s in 1:min(g, h+t-1); init = 0.0))
        (c, z)
    end
end
# A sum beside a single lag that is longer than it.
@kernel both(phi::V, x::V, past::V) = begin
    p, h = length(phi), length(past)
    y = scan(x, eachindex(x); init = 0.0, history = past) do c, e, t, earlier
        z = e + 0.1 * earlier[t] + sum(phi[k] * earlier[h+t-k] for k in 1:p; init = 0.0)
        (c, z)
    end
end
# A lag of a whole series: no size in the kernel is that long.
@kernel far(x::V, past::V, width::Int) = begin
    h = length(past)
    y = scan(x, eachindex(x); init = 0.0, history = past) do c, e, t, earlier
        z = e + (t > width ? 0.5 * earlier[h+t-width] : 0.0)
        (c, z)
    end
end

@testset "A scan keeps the part of its history that its sums read" begin
    x(n) = [abs(sin(1.3i)) for i in 1:n]
    for (k, inputs) in ((lags, n -> (; phi = [0.5, 0.2, -0.1], x = x(n), past = [0.3, 0.1, 0.2])),
                        (available, n -> (; w = [0.4, 0.3, 0.2, 0.1], x = x(n), past = [0.3, 0.6])),
                        (both, n -> (; phi = [0.5, 0.2], x = x(n), past = [0.3, 0.1, 0.2])))
        few, many = emit(k, inputs(3)), emit(k, inputs(60))
        @test few.text == many.text
        # `port2` are the steps: none of the state's sizes is theirs.
        @test !occursin("zeros(lengthof(port2))", many.text)
        for n in (1, 3, 60)
            @test evaluate(emit(k, inputs(n)), inputs(n)) ≈ native(k, inputs(n))
        end
    end
    whole = (; x = x(12), past = [0.3], width = 7)
    @test occursin("zeros(lengthof(port1))", emit(far, whole).text)
    @test evaluate(emit(far, whole), whole) ≈ native(far, whole)
end

@kernel gamma(x::V, shape::Float64, rate::Float64) = begin
    y = plate(x) do v
        v > 0 ? shape * log(rate) - SpecialFunctions.loggamma(shape) + (shape - 1) * log(v) - rate * v : -Inf
    end
end

@testset "Shared work in a branch is computed once" begin
    d = (; x = [0.5, -1.0, 2.0], shape = 2.0, rate = 1.5)
    src = emit(gamma, d)
    # One guard for all rows, so a scalar: only `log(v)` has an entry per row.
    @test occursin("log(ifelse(lany(", src.text)
    @test count("log.(", src.text) == 1
    @test evaluate(src, d) ≈ native(gamma, d)
    # Where no row takes the branch, its operands may be invalid.
    none = (; x = [-0.5, -1.0], shape = 2.0, rate = -1.0)
    @test evaluate(emit(gamma, none), none) == native(gamma, none) == [-Inf, -Inf]
end

end
