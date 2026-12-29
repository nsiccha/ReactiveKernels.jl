module JAXIndexRangeTests
# An index that a scan or a plate takes from a range is checked once, while JAX
# traces the module: `scan(eachindex(y)) do s, t` checked `y[t]` again at every
# step, though every `t` is an index of `y`. The check stays where it can fail.

using ReactiveKernels, Test
include("jax_python.jl")

const V, I, Rows = Vector{Float64}, Vector{Int}, Vector{Vector{Float64}}
const CASES = NamedTuple[]
case(name, kernel, args; have, data = (), want = :total, grad = false) =
    push!(CASES, (; name, kernel, args, have, data, want, grad))

@kernel by_index(phi::Float64, y::V, mu::V) = begin
    path = scan(eachindex(y); init = 0.0) do s, t
        next = phi * s + mu[t] - y[t]
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel by_axis(phi::Float64, y::V, mu::V) = begin
    path = scan(axes(y, 1); init = 0.0) do s, t
        next = phi * s + mu[t] - y[t]
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel lagged(phi::Float64, y::V, first::Int) = begin
    z = phi .* y
    path = scan(first:length(y); init = 0.0) do s, t
        next = phi * s + z[t - 1] * y[t]
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel looked_up(phi::Float64, y::V, g::I) = begin
    z = phi .* y
    path = scan(eachindex(g); init = 0.0) do s, t
        next = phi * s + z[g[t]]
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel looked_up_where_present(phi::Float64, y::V, g::I) = begin
    z = phi .* y
    path = scan(eachindex(g); init = 0.0) do s, t
        next = phi * s + (g[t] > 0 ? z[g[t]] : 1.0)
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel counted_down(phi::Float64, y::V) = begin
    z = phi .* y
    n = length(y)
    path = scan(1:n; init = 0.0) do s, t
        next = phi * s + z[n - t + 1]
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel with_history(phi::Float64, y::V) = begin
    path = scan(eachindex(y); init = 0.0, history = 0.5) do s, t, earlier
        next = phi * (t > 1 ? earlier[t - 1] : s) + y[t]
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel inner_loop(phi::Float64, y::V) = begin
    z = phi .* y
    path = scan(eachindex(y); init = 0.0) do s, t
        next = s + sum(z[k] for k in 1:t)
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel cells_by_index(phi::Float64, y::V, x::V) = begin
    z = phi .* y
    cells = plate(eachindex(z), Ref(z), Ref(x)) do i, z, x
        z[i]^2 + x[i]
    end
    total = sum(cells)
    return total
end
@kernel cells_of_a_range(phi::Float64, y::V) = begin
    z = phi .* y
    cells = plate(2:length(z), Ref(z)) do i, z
        z[i] * z[i - 1]
    end
    total = sum(cells)
    return total
end
@kernel rows_by_index(phi::Float64, rows::Rows) = begin
    cells = plate(rows, Ref(phi)) do r, phi
        z = phi .* r
        path = scan(eachindex(r); init = 0.0) do s, t
            next = phi * s + z[t]
            (next, next)
        end
        sum(path)
    end
    total = sum(cells)
    return total
end

const Y, MU = [0.5, -1.0, 2.0, 0.25], [1.0, 0.5, -0.5, 2.0]
for data in ((), (:y, :mu)), k in (by_index, by_axis)
    from = isempty(data) ? "inputs" : "data"
    case("$k of $from", k, (0.5, Y, MU); have = (:phi, :y, :mu), data, grad = true)
    case("$k of $from, a longer vector beside", k, (0.5, Y[1:3], MU); have = (:phi, :y, :mu), data, grad = true)
    case("$k of $from, a shorter vector beside", k, (0.5, Y, MU[1:3]); have = (:phi, :y, :mu), data)
    case("$k of $from, no entry", k, (0.5, Float64[], Float64[]); have = (:phi, :y, :mu), data)
end
case("a lag from the second entry", lagged, (0.5, Y, 2); have = (:phi, :y, :first), data = (:y, :first), grad = true)
case("a lag from the first entry", lagged, (0.5, Y, 1); have = (:phi, :y, :first), data = (:y, :first))
case("a lag from past the end", lagged, (0.5, Y, 9); have = (:phi, :y, :first), data = (:y, :first))
case("a looked-up entry", looked_up, (0.5, Y, [4, 1, 1, 3, 2]); have = (:phi, :y, :g), data = (:y, :g), grad = true)
case("a looked-up entry past the end", looked_up, (0.5, Y, [4, 1, 5]); have = (:phi, :y, :g), data = (:y, :g))
case("a looked-up entry before the start", looked_up, (0.5, Y, [4, 0, 1]); have = (:phi, :y, :g), data = (:y, :g))
case("a looked-up entry of an input", looked_up, (0.5, Y, [4, 1, 5]); have = (:phi, :y, :g))
case("a guarded entry", looked_up_where_present, (0.5, Y, [4, 0, 1]); have = (:phi, :y, :g), data = (:y, :g), grad = true)
case("a guarded entry past the end", looked_up_where_present, (0.5, Y, [4, 0, 5]); have = (:phi, :y, :g), data = (:y, :g))
for data in ((), (:y,))
    from = isempty(data) ? "inputs" : "data"
    case("counted down, $from", counted_down, (0.5, Y); have = (:phi, :y), data, grad = true)
    case("with history, $from", with_history, (0.5, Y); have = (:phi, :y), data, grad = true)
    case("a loop up to the index, $from", inner_loop, (0.5, Y); have = (:phi, :y), data, grad = true)
    case("cells of a range, $from", cells_of_a_range, (0.5, Y); have = (:phi, :y), data, grad = true)
end
case("cells by index", cells_by_index, (0.5, Y, MU); have = (:phi, :y, :x), grad = true)
case("cells by index, a shorter vector beside", cells_by_index, (0.5, Y, MU[1:3]); have = (:phi, :y, :x))
case("ragged rows by index", rows_by_index, (0.5, [Y, Float64[], [1.0]]); have = (:phi, :rows), data = (:rows,), grad = true)

# In `w[getindex(q, end - 1)]` the `end` is that of `w`, in whose brackets it stands.
@kernel ends_of_the_outer_array(w::V, q::I, rows::I) = begin
    called = w[getindex(q, end - 1)] + 10.0 * w[q[end - 1]]
    viewed = sum(view(w, view(q, 1:3))) + w[sum(view(q, 1:end-4))]
    both = w[getindex(q, end - q[end - 6])] + w[getindex(q, getindex(q, end - 1))]
    matrix = reshape(w, 2, 3)[getindex(q, end), getindex(q, begin + 1)]
    cells = plate(rows) do r
        r * w[getindex(q, end - r)] + sum(w[getindex(q, end - r - j)] for j in 1:2; init = 0.0)
    end
    # The indexed expression stands in the outer brackets, its own index does not.
    indexed = w[getindex(q, end - 1:end)[1]] + 10.0 * w[getindex(q, 1:end)[end - 2]] +
        100.0 * w[view(q, 1:end)[end - 3]] + 1000.0 * w[(q .* 0 .+ end)[1]]
    four = (w[1], w[2], w[3], w[4])
    tuples = four[getindex(q, end - 1)] + 10.0 * four[end - 1] + 100.0 * four[begin + 1] +
        1000.0 * w[(3, 5, 1)[end - 1]]
    total = called + 100.0 * viewed + 1000.0 * both + 1.0e4 * matrix + 1.0e5 * sum(cells) +
        1.0e6 * indexed + 1.0e7 * tuples
    return total
end
case("ends_of_the_outer_array", ends_of_the_outer_array,
     ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [1, 2, 3, 4, 5, 6, 1, 1], [1, 2, 3]); have = (:w, :q, :rows), grad = true)
@kernel ends_of_ragged_rows(phi::Float64, rows::Rows, ix::Vector{I}) = begin
    cells = plate(rows, ix, Ref(phi)) do x, i, phi
        phi * x[getindex(i, end)] + 10.0 * x[getindex(i, end - 1:end)[1]]^2 * phi + 100.0 * x[i[end - 1]]
    end
    total = sum(cells)
    return total
end
case("ends_of_ragged_rows", ends_of_ragged_rows,
     (0.5, [[0.5, 1.5, 2.5, 3.5], [4.0, 5.0], [6.0, 7.0, 8.0]], [[1, 2, 3, 1, 1], [2, 1, 1], [1, 3, 2, 2, 1]]);
     have = (:phi, :rows, :ix), data = (:rows, :ix), grad = true)

@testset "indices of a range give Julia's results" begin
    rk_jax_test_cases(CASES)
end

# The runtime checks of a module that are not under a condition known while tracing. The
# default mode reports the checks of a run of code together (`test_jax_gathered_checks.jl`);
# `:debug_check` writes the same checks one by one.
function unproven(k; have, data = ())
    src = isempty(data) ? jax_source(k; have, want = :total, runtime_checks = :debug_check) :
        jax_source(k; have, want = :total, data, runtime_checks = :debug_check)
    lines = split(src.text, "\n")
    count(eachindex(lines)) do i
        occursin(r"^\s*_rk_check\(.*BoundsError: index outside array axis", lines[i]) &&
            !occursin(r"^\s*if not .*:$", lines[i-1])
    end
end
@testset "an index of a range is not checked at every step" begin
    @test unproven(by_index; have = (:phi, :y, :mu)) == 0
    @test unproven(by_index; have = (:phi, :y, :mu), data = (:y, :mu)) == 0
    @test unproven(by_axis; have = (:phi, :y, :mu), data = (:y, :mu)) == 0
    @test unproven(lagged; have = (:phi, :y, :first), data = (:y, :first)) == 0
    @test unproven(looked_up; have = (:phi, :y, :g), data = (:y, :g)) == 0
    @test unproven(cells_by_index; have = (:phi, :y, :x)) == 0
    @test unproven(cells_of_a_range; have = (:phi, :y)) == 0
    # Nothing is known about an index vector that is a plain input.
    @test unproven(looked_up; have = (:phi, :y, :g)) == 1
end

end
