module JAXIndependentStepTests
# Loops with independent steps that still ran one step after another: a loop that starts
# after the first entry, `for t in 2:n`, a step that reads or updates its own entry,
# `y[t] += v`, and a step that writes with dots, `A[:, j] .= v`. Their steps run side by
# side now. An update computes its index once, `counts[f(x)] += 1`.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const M = Matrix{Float64}
const CASES = NamedTuple[]
const KERNELS = Dict{Symbol,Any}()
@traceable function lagged(x, a)
    mu = zeros(length(x))
    for t in 2:length(x)
        mu[t] = a * x[t - 1]
    end
    mu
end
@traceable function kept_start(x, a)
    y = copy(x)
    for t in 3:length(x)
        y[t] = a * x[t - 2] + y[t]
    end
    y
end
@traceable function two_arrays(x, a)
    n = length(x)
    mean = fill(a, n)
    spread = ones(n)
    for t in 2:n
        mean[t] = x[t] - x[t - 1]
        spread[t] = exp(a * x[t]) + mean[t]
    end
    vcat(mean, spread)
end
@traceable function matrix_rows(x, a)
    out = fill(a, length(x), 2)
    for t in 2:length(x)
        out[t, 1] = x[t - 1]
        out[t, 2] = x[t] * a
    end
    vec(out)
end
@traceable function matrix_columns(x, a)
    out = zeros(2, length(x))
    for t in 2:length(x)
        out[:, t] = [x[t - 1], a * t]
    end
    vec(out)
end
@traceable function some_entries(x, a)
    y = copy(x)
    for t in 2:length(x)
        if x[t] > 0
            y[t] = a * x[t]
        end
    end
    y
end
@traceable function past_the_end(x, a)
    y = zeros(length(x))
    for t in 2:length(x)
        y[t] = a * x[t + 1]
    end
    y
end
@traceable function checked_values(x, a)
    y = zeros(length(x))
    for t in 2:length(x)
        x[t] < -5 && throw(DomainError(x[t], "too small"))
        y[t] = a * x[t - 1]
    end
    y
end
@traceable function updated(x, a)
    y = copy(x)
    for t in eachindex(x)
        y[t] += a * x[t]
        y[t] *= y[t]
    end
    y
end
@traceable function own_entry(x, a)
    y = copy(x)
    for t in 2:length(x)
        y[t] = a * y[t] + x[t - 1]
        x[t] > 1 && (y[t] -= 1)
    end
    y
end
@traceable function whole_numbers(x, a)
    counts = zeros(Int, length(x))
    for t in eachindex(x)
        counts[t] += x[t] > 0 ? 2 : 1
        counts[t] += 1.0
    end
    a .* x .* counts
end
@traceable function dotted_columns(x, a)
    out = ones(length(x), 3)
    for j in 1:3
        out[:, j] .= x .* j
        out[:, j] .+= a
        out[:, j] .*= out[:, j]
    end
    vec(out)
end
@traceable function dotted_rows(x, a)
    out = ones(length(x), 3)
    for t in 2:length(x)
        out[t, :] .-= a * x[t]
        out[t, 1:2] .= out[t, 3]
    end
    vec(out)
end
@traceable function product_by_hand(x, a)
    A = [a * x[i] + j for i in eachindex(x), j in 1:2]
    C = zeros(length(x), 2)
    for i in eachindex(x)
        for j in 1:2, k in 1:2
            C[i, j] += A[i, k] * (j + k)
        end
    end
    vec(C)
end
@traceable function histogram(x, a)
    counts = zeros(4)
    for i in eachindex(x)
        counts[searchsortedfirst([0.0, 1.0, 1.8], x[i])] += a * x[i]
    end
    counts
end
@traceable function last_entry(x, a)
    y = [x; a]
    for t in eachindex(x)
        y[end] += x[t] * a
        y[max(end - 1, 1)] *= 2
    end
    y
end
# These steps depend on each other, or do not end at the array's last entry.
@traceable function own_and_before(x, a)
    y = copy(x)
    for t in 2:length(x)
        y[t] += a * y[t - 1]
    end
    y
end
@traceable function other_column(x, a)
    out = ones(length(x), 3)
    for j in 1:3
        out[:, j] .= x .* j .+ out[:, 1]
    end
    vec(out)
end
@traceable function running(x, a)
    y = copy(x)
    for t in 2:length(x)
        y[t] = a * y[t - 1] + x[t]
    end
    y
end
@traceable function inner_ones(x, a)
    y = copy(x)
    for t in 2:length(x)-1
        y[t] = x[t - 1] + a * x[t + 1]
    end
    y
end
@traceable function from_zero(x, a)
    y = zeros(length(x))
    for t in 0:length(x)-1
        y[t + 1] = a * x[t + 1]
    end
    y
end
const MAPPED = (lagged, kept_start, two_arrays, matrix_rows, matrix_columns, some_entries,
                updated, own_entry, whole_numbers, dotted_columns, dotted_rows)
for f in (MAPPED..., past_the_end, checked_values, product_by_hand, histogram, last_entry, own_and_before, other_column,
          running, inner_ones, from_zero)
    k = @eval @kernel $(Symbol(:kernel_of_, f))(x::V, a::Float64) = begin
        y = $f(x, a)
        total = sum(y .* cos.(y)) + length(y)
        return total
    end
    KERNELS[Symbol(f)] = k
    for (label, x) in ("four entries" => [0.5, 1.5, -0.25, 2.0], "two entries" => [0.5, -1.5], "one entry" => [0.5],
                       "none" => Float64[], "a low value" => [0.5, 1.25, -6.0])
        push!(CASES, (; name = "$f, $label", kernel = k, args = (x, 0.7), have = (:x, :a), data = (), want = :total,
                      grad = !isempty(x)))
    end
end

@testset "loops with independent steps give Julia's results" begin
    rk_jax_test_cases(CASES)
end
@testset "$f runs its steps side by side" for f in MAPPED
    text = jax_source(KERNELS[Symbol(f)]; have = (:x, :a), want = :total).text
    @test occursin(r"_rk_(mapped|checked)_rows\(position", text) && !occursin("fori_loop(", text)
end
@testset "the index of an update is computed once" begin
    text = jax_source(KERNELS[:histogram]; have = (:x, :a), want = :total).text
    @test count("_rk_search(", split(text, "def histogram(")[2]) == 1
end

end
