module JAXJoinedRowTests
# `reduce(vcat, cells)` where each cell is as long as a row of the data. `prepare_data`
# has located the entries of those rows, and the module searched for them again at
# every call.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const Rows = Vector{V}
const R = [[0.5, 1.5, -0.25], [2.0], [0.75, 1.25]]
const CASES = NamedTuple[]
function check(name, kernel, args, have; data = have[2:end])
    push!(CASES, (; name, kernel, args, have, data, want = :total, grad = true))
end

@kernel joined(s::Float64, x::Rows) = begin
    cells = plate(x, Ref(s)) do r, s
        s .* r
    end
    y = reduce(vcat, cells)
    total = sum(abs2, y) + y[2] - y[end]
    return total
end
for (what, x) in ("rows" => R, "an empty row" => [[1.5, 2.0], Float64[], [0.5]], "one length" => [[1.0, 2.0], [3.0, 4.0]],
                  "an empty first row" => [Float64[], [0.5, 1.5]])
    check(what, joined, (1.3, x), (:s, :x))
end

@kernel two_inputs(s::Float64, x::Rows, y::Rows) = begin
    cells = plate(x, y, Ref(s)) do r, q, s
        exp.(s .* r) .- q
    end
    joined = reduce(vcat, cells)
    total = sum(joined .* eachindex(joined))
    return total
end
check("two inputs", two_inputs, (0.4, R, map(r -> r .^ 2, R)), (:s, :x, :y))

check("one entry beside a row", two_inputs, (0.4, R, [[2.0], [0.5], [1.0, 3.0]]), (:s, :x, :y))
check("rows that do not fit", two_inputs, (0.4, R, [[2.0, 1.0], [0.5], [1.0, 3.0]]), (:s, :x, :y))
check("rows without entries", two_inputs, (0.4, [Float64[], Float64[]], [Float64[], Float64[]]), (:s, :x, :y))

# Rows that data selects.
@kernel selected(s::Float64, x::Rows, which::Vector{Int}) = begin
    cells = plate(which, Ref(x), Ref(s)) do i, x, s
        s .* x[i]
    end
    joined = reduce(vcat, cells)
    total = sum(joined .* eachindex(joined))
    return total
end
for (what, which) in ("selected rows" => [3, 1, 1, 2], "every row" => [2, 3, 1], "a row past the end" => [3, 4],
                      "only rows past the end" => [4, 4, 4], "row 0" => [2, 0, 1])
    check(what, selected, (0.4, R, which), (:s, :x, :which))
end
# Of rows that a plate made.
@kernel selected_cells(s::Float64, x::Rows, which::Vector{Int}) = begin
    cells = plate(x, Ref(s)) do r, s
        s .* r
    end
    joined = reduce(vcat, cells[which])
    total = sum(joined .* eachindex(joined))
    return total
end
check("selected cells", selected_cells, (0.4, R, [3, 1, 1, 2]), (:s, :x, :which))
check("selected cells past the end", selected_cells, (0.4, R, [3, 4]), (:s, :x, :which))

const Designs = [[1.0 2.0; 0.5 -1.0; 0.25 3.0], [2.0 0.5]]
@kernel predictions(b::V, X::Vector{Matrix{Float64}}, y::V) = begin
    cells = plate(X, Ref(b)) do A, b
        A * b
    end
    total = sum(abs2, reduce(vcat, cells) .- y)
    return total
end
check("a matrix per cell", predictions, ([0.5, -1.5], Designs, [1.0, 2.0, 3.0, 4.0]), (:b, :X, :y))

@testset "joined rows give Julia's results" begin
    rk_jax_test_cases(CASES)
end

# A row number outside a list of rows gave the numbers of another row.
@kernel row_sums(s::Float64, x::Rows, which::Vector{Int}) = begin
    cells = plate(which, Ref(x), Ref(s)) do i, x, s
        sum(s .* x[i])
    end
    total = sum(cells)
    return total
end
@kernel one_row(s::Float64, x::Rows, i::Int) = begin
    total = s * sum(x[i])
    return total
end
# The last row whose number the parameter decides.
@kernel computed_row(s::Float64, x::Rows) = begin
    i = s > 1.5 ? 4 : 3
    total = s * sum(x[i])
    return total
end
@kernel in_a_loop(s::Float64, x::Rows, n::Int) = begin
    total = begin
        t = 0.0
        for i in 1:n
            t += s * x[i][1]
        end
        t
    end
    return total
end
# A branch that does not run reads no row.
@kernel unread(s::Float64, x::Rows, which::Vector{Int}) = begin
    cells = plate(which, Ref(x), Ref(s)) do i, x, s
        i <= length(x) ? s * sum(x[i]) : s^2
    end
    total = sum(cells)
    return total
end
const ROWS = NamedTuple[]
row(name, kernel, args, have; data = have[2:end]) =
    push!(ROWS, (; name, kernel, args, have, data, want = :total, grad = true))
for which in ([3, 1], [4, 1], [0, 1])
    row("row_sums, $which", row_sums, (0.4, R, which), (:s, :x, :which))
end
for i in (3, 4, 0, -1)
    row("one row, $i", one_row, (0.4, R, i), (:s, :x, :i))
end
row("a computed row", computed_row, (0.4, R), (:s, :x))
row("a computed row past the end", computed_row, (1.6, R), (:s, :x))
row("a loop over the rows", in_a_loop, (0.4, R, 3), (:s, :x, :n))
row("a loop past the rows", in_a_loop, (0.4, R, 4), (:s, :x, :n))
row("an unread row", unread, (0.4, R, [3, 5, 1]), (:s, :x, :which))
@testset "row numbers are checked as in Julia" begin
    rk_jax_test_cases(ROWS)
end

@testset "the entries of $what are not searched at every call" for (what, k, have) in (
        ("one input", joined, (:s, :x)), ("two inputs", two_inputs, (:s, :x, :y)),
        ("selected rows", selected, (:s, :x, :which)))
    text = jax_source(k; have, want = :total, data = have[2:end]).text
    @test occursin("_rk_located_entries(", text)
    @test !occursin("jnp.nonzero(", text)
end
@testset "valid data need no check at run time" begin
    # `prepare_data` proves the row numbers: the check stands behind its verdict.
    text = jax_source(row_sums; have = (:s, :x, :which), want = :total, data = (:x, :which)).text
    lines = split(split(text, "\ndef kernel(")[2], "\n")
    checks = findall(contains("BoundsError"), lines)
    @test length(checks) == 1
    @test all(k -> contains(lines[k-1], "if not (0 <= _rk_cell_index_bound"), checks)
end

end
