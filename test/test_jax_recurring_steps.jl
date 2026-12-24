module JAXRecurringStepTests
# A loop that stores a recurrence, `y[t] = a * y[t - 1] + x[t]`. The loop carried the whole
# array, so the derivative of each step was as long as the array, and the gradient's time
# grew with the square of the length. The loop carries only the entries that a step reads
# now, and returns the stored ones together. So does a loop that stores a value it carries.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const CASES = NamedTuple[]
const KERNELS = Dict{Symbol,Any}()

@traceable function one_back(x, a)
    y = zeros(length(x))
    for t in 2:length(x)
        y[t] = a * y[t - 1] + x[t]
    end
    y
end
@traceable function two_back(x, a)
    y = copy(x)
    for t in 3:length(x)
        y[t] = a * y[t - 1] - 0.3 * y[t - 2] + x[t]
    end
    y
end
@traceable function only_two_back(x, a)
    y = copy(x)
    for t in 3:length(x)
        y[t] = a * y[t - 2] + x[t - 1]
    end
    y
end
@traceable function updated(x, a)
    y = copy(x)
    for t in 2:length(x)
        y[t] += a * y[t - 1]
        y[t] *= 0.3 * y[t - 1]
    end
    y
end
# An entry that some steps leave as it is.
@traceable function some_steps(x, a)
    y = copy(x)
    for t in 2:length(x)
        if x[t] > 0
            y[t] = a * y[t - 1] + 1
        elseif y[t - 1] > 1
            y[t] -= y[t - 1]
        end
    end
    y
end
@traceable function several_arrays(x, a)
    n = length(x)
    level = fill(a, n)
    trend = zeros(n)
    seen = zeros(Int, n)
    for t in 2:n
        level[t] = a * x[t] + (1 - a) * (level[t - 1] + trend[t - 1])
        trend[t] = 0.5 * (level[t] - level[t - 1])
        seen[t] = seen[t - 1] + (x[t] > 0 ? 2 : 1)
    end
    vcat(level, trend, a .* seen)
end
@traceable function matrix_rows(x, a)
    out = ones(length(x), 3)
    for t in 2:length(x)
        for j in 1:3
            out[t, j] = a * out[t - 1, j] + j * x[t] + sum(out[t - 1, :])
        end
    end
    vec(out)
end
@traceable function matrix_columns(x, a)
    out = fill(a, length(x), 4)
    for j in 2:4
        out[:, j] .= a .* out[:, j - 1] .+ x
    end
    vec(out)
end
@traceable function checked_values(x, a)
    y = zeros(length(x))
    for t in 2:length(x)
        x[t] < -5 && throw(DomainError(x[t], "too small"))
        y[t] = a * y[t - 1] + x[t]
        y[t] > 3 && throw(ArgumentError("too large"))
    end
    y
end
# A value that the loop carries, and each step stores.
@traceable function carried_number(x, a)
    y = zeros(length(x))
    s = 0.5
    for t in eachindex(x)
        s = a * s + x[t]
        y[t] = s
    end
    y .+ s
end
@traceable function carried_and_back(x, a)
    y = copy(x)
    s, n = 0, 0
    for t in 2:length(x)
        s += a * x[t]
        n += x[t] > 0
        y[t] = s + y[t - 1]
    end
    y .* s .+ n
end
@traceable function carried_vector(x, a)
    out = zeros(2, length(x))
    m = [a, 1.0]
    for t in eachindex(x)
        m = [0.5 * m[1] + a * m[2], x[t] - 0.2 * m[1]]
        out[:, t] = m
    end
    vcat(vec(out), m)
end
@traceable function carried_in_place(x, a)
    out = zeros(length(x), 2)
    m = [a, 1.0]
    for t in eachindex(x)
        m[1] += a * m[2] + x[t]
        m[2] *= 0.5
        for j in 1:2
            out[t, j] = m[j]
        end
    end
    vcat(vec(out), m)
end
@traceable function shared_random_walk(x, a)
    y = zeros(length(x))
    low = Inf
    for t in eachindex(x)
        local step = a * x[t]
        low = min(low, step)
        low < -3 && throw(DomainError(low, "too low"))
        y[t] = low + step
    end
    y
end
@traceable function past_the_end(x, a)
    y = zeros(length(x))
    for t in 2:length(x)
        y[t] = a * y[t - 1] + x[t + 1]
    end
    y
end
# These keep the loop that carries the array.
@traceable function data_steps_back(x, a)
    y = copy(x)
    for t in 3:length(x)
        k = x[t] > 0 ? 1 : 2
        y[t] = a * y[t - k] + x[t]
    end
    y
end
@traceable function first_entry(x, a)
    y = copy(x)
    for t in 2:length(x)
        y[t] = a * y[t - 1] + y[1]
    end
    y
end
@traceable function one_ahead(x, a)
    y = copy(x)
    for t in 2:length(x)-1
        y[t] = a * y[t - 1] + y[t + 1]
    end
    y
end
@traceable function writes_back(x, a)
    y = copy(x)
    for t in 2:length(x)
        y[t] = a * y[t - 1]
        y[t - 1] += 1
    end
    y
end
@traceable function too_far_back(x, a)
    y = copy(x)
    for t in 2:length(x)
        y[t] = a * y[t - 2] + x[t]
    end
    y
end
# Steps that store at some times only, read each other's arrays, or read another column.
@traceable function skipped_steps(x, a)
    y = copy(x)
    for t in 2:length(x)
        x[t] < 0 && continue
        y[t] = a * y[t - 1] + x[t]
    end
    y
end
@traceable function sometimes(x, a)
    y = fill(0.25, length(x))
    for t in 2:length(x)
        if x[t] > 0
            y[t] = a * y[t - 1] + x[t]
        end
    end
    y
end
@traceable function swapped(x, a)
    y = copy(x); z = fill(a, length(x))
    for t in 2:length(x)
        y[t] = a * z[t - 1] + x[t]
        z[t] = y[t - 1] - z[t - 1]
    end
    y .* z
end
@traceable function counted(x, a)
    n = zeros(Int, length(x)); y = zeros(length(x))
    for t in 2:length(x)
        n[t] = n[t - 1] + (x[t] > 0 ? 1.0 : 2.0)
        y[t] = n[t] / 2 + a
    end
    y
end
@traceable function last_seen(x, a)
    y = copy(x); m = 0.0; k = 0
    for t in 2:length(x)
        y[t] = a * y[t - 1] + x[t]
        if y[t] > m
            m = y[t]; k = t
        end
    end
    y .+ m .* k
end
@traceable function inner_loops(x, a)
    y = zeros(length(x), 3)
    for t in 2:length(x)
        for j in 2:3
            y[t, j] = a * y[t - 1, j - 1] + x[t] * y[t, j - 1]
        end
        y[t, 1] = x[t] + y[t - 1, 3]
    end
    vec(sum(y; dims = 2))
end
@traceable function diagonal_entries(x, a)
    y = zeros(length(x), length(x))
    for t in 2:length(x)
        y[t, t - 1] = a * y[t - 1, t - 1] + x[t]
        y[t, t] = y[t, t - 1] - y[t - 1, t]
    end
    vec(sum(y; dims = 1))
end
@traceable function row_kept(x, a)
    y = zeros(length(x), 2); kept = zeros(2)
    for t in 2:length(x)
        kept = y[t - 1, :]
        y[t, 1] = a * kept[2] + x[t]
        y[t, 2] = kept[1] + sum(y[t - 1, :])
    end
    y[:, 1] .+ sum(kept)
end
# The step is not the loop's own, or the array has a second name.
@traceable function moved_index(x, a)
    y = zeros(length(x))
    for t in 2:length(x)
        t = min(t, 3)
        y[t] = a * y[t - 1] + x[t]
    end
    y
end
@traceable function left_early(x, a)
    y = zeros(length(x))
    for t in 2:length(x)
        y[t] = a * y[t - 1] + x[t]
        y[t] > 2 && break
    end
    y
end
@traceable function shadowed_back(x, a)
    y = copy(x)
    for t in 3:length(x)
        y[t] = a * y[t - 1] + sum(y[t - 1] for t in 2:3)
    end
    y
end
@traceable function second_name(x, a)
    y = copy(x); z = y
    for t in 2:length(x)
        y[t] = a * z[t - 1] + x[t]
    end
    z
end

const RECURRING = (one_back, two_back, only_two_back, updated, some_steps, several_arrays, matrix_rows,
                   matrix_columns, checked_values, carried_number, carried_and_back, carried_vector,
                   carried_in_place, shared_random_walk, past_the_end, skipped_steps, sometimes,
                   swapped, counted, last_seen, inner_loops, diagonal_entries, row_kept)
const CARRIED = (data_steps_back, first_entry, one_ahead, writes_back, too_far_back, moved_index,
                 left_early, shadowed_back, second_name)
for f in (RECURRING..., CARRIED...)
    k = @eval @kernel $(Symbol(:kernel_of_, f))(x::V, a::Float64) = begin
        y = $f(x, a)
        total = sum(y .* cos.(y)) + length(y)
        return total
    end
    KERNELS[Symbol(f)] = k
    for (label, x) in ("five entries" => [0.5, 1.5, -0.25, 2.0, 0.75], "two entries" => [0.5, -1.5],
                       "one entry" => [0.5], "none" => Float64[], "a low value" => [0.5, 1.25, -6.0, 9.0],
                       "a large value" => [0.5, 9.0, -6.0])
        push!(CASES, (; name = "$f, $label", kernel = k, args = (x, 0.7), have = (:x, :a), data = (), want = :total,
                      grad = !isempty(x)))
    end
end

# In a plate: each cell has a loop of its own.
@kernel per_group(a::V, xs::Vector{V}) = begin
    terms = plate(a, xs) do a, x
        sum(abs2, one_back(x, a)) + sum(two_back(x, a))
    end
    total = sum(terms)
    return total
end
for (label, xs) in ("groups of one length" => [[0.5, 1.5, -0.25], [1.0, 2.0, 3.0]],
                    "groups of several lengths" => [[0.5, 1.5, -0.25, 2.0], [1.0], [0.3, -0.1]])
    push!(CASES, (; name = "a plate, $label", kernel = per_group, args = ([0.7, -0.4, 0.2][eachindex(xs)], xs),
                  have = (:a, :xs), data = (:xs,), want = :total, grad = true))
end

@testset "loops that store a recurrence give Julia's results" begin
    rk_jax_test_cases(CASES)
end
source(f) = jax_source(KERNELS[Symbol(f)]; have = (:x, :a), want = :total).text
@testset "$f carries only the entries it reads" for f in RECURRING
    text = source(f)
    @test occursin("_rk_recurring_rows(position", text) && !occursin("fori_loop(", text)
end
@testset "$f carries its array" for f in CARRIED
    @test !occursin("_rk_recurring_rows(", source(f))
end
end
