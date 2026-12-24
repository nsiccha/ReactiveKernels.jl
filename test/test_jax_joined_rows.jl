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
check("rows that are no data", joined, (1.3, R), (:s, :x); data = ())

@kernel two_inputs(s::Float64, x::Rows, y::Rows) = begin
    cells = plate(x, y, Ref(s)) do r, q, s
        exp.(s .* r) .- q
    end
    joined = reduce(vcat, cells)
    total = sum(joined .* eachindex(joined))
    return total
end
check("two inputs", two_inputs, (0.4, R, map(r -> r .^ 2, R)), (:s, :x, :y))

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

@testset "the entries of $what are not searched at every call" for (what, k, have) in (
        ("one input", joined, (:s, :x)), ("two inputs", two_inputs, (:s, :x, :y)))
    text = jax_source(k; have, want = :total, data = have[2:end]).text
    @test occursin("_rk_located_entries(", text)
    @test !occursin("jnp.nonzero(", text)
end

end
