module JAXMappedReductionTests
# `sum(f, x)` and `prod(f, x)`: Julia's value and slope in every plate layout, and Julia's
# error where `x` has no entry and Julia knows no result for `f`. Then other functions that
# read all of a cell's row, which the `:chains` layout can hold without computing it.
using ReactiveKernels, LinearAlgebra, Test
include("jax_python.jl")

const Rows = Vector{Vector{Float64}}
@traceable shifted(p, c) = sqrt(p * c[1])
@kernel summed(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(p -> sqrt(x * p), y); end
    total = sum(z)
end
@kernel summed_from(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(p -> sqrt(x * p), y; init = 0.0) + sum(p -> sqrt(x * p), y .+ 1.0; init = x); end
    total = sum(z)
end
@kernel multiplied(x::Float64, b::Rows) = begin
    z = plate(b) do y; prod(p -> x * p, y); end
    total = sum(z)
end
@kernel multiplied_from(x::Float64, b::Rows) = begin
    z = plate(b) do y; prod(p -> x * p, y; init = 1.0); end
    total = sum(z)
end
@kernel largest(x::Float64, b::Rows) = begin
    z = plate(b) do y; maximum(p -> x * p, y); end
    total = sum(z)
end
# Functions of which Julia knows the sum and the product over nothing.
@kernel known(x::Float64, b::Rows) = begin
    z = plate(b) do y; x * sum(abs2, y) + prod(abs, y); end
    total = sum(z)
end
# A dotted call of a local function, and one beside a vector that is no row.
@kernel dotted(x::Float64, b::Rows) = begin
    z = plate(b) do y; g = p -> sqrt(x * p); sum(g.(y)) + sum(g.(y .+ 1.0)) + sum(shifted.(y, Ref([x, 2.0]))); end
    total = sum(z)
end
@kernel masked(x::Float64, t::Float64, v::Vector{Float64}) = begin
    total = sum(a -> sqrt(x * a), v[[t * i > 1.0 for i in 1:length(v)]])
end
@kernel masked_product(x::Float64, t::Float64, v::Vector{Float64}) = begin
    total = prod(a -> x * a, v[[t * i > 1.0 for i in 1:length(v)]])
end
@kernel guarded(x::Float64, t::Float64, v::Vector{Float64}) = begin
    kept = v[[t * i > 1.0 for i in 1:length(v)]]
    total = isempty(kept) ? x : sum(a -> sqrt(x * a), kept)
end
@kernel whole(x::Float64, v::Vector{Float64}) = begin
    total = sum(a -> sqrt(x * a), v)
end
@kernel map_whole(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    kept = v[v .> 0.0]
    total = sum(map((a, c) -> sqrt(x * a * c), kept, w))
end
@kernel paired_rows(x::Float64, b::Rows, w::Vector{Int}) = begin
    total = map((y, c) -> count(y .> x) + c, b, w)
end
@kernel map_vector(x::Float64, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, Ref(w)) do y, u
        sum(sum.(map(p -> sqrt.(x .* p .* u), y)))
    end
    total = sum(z)
end
@kernel whole_matrix(x::Float64, m::Matrix{Float64}) = begin
    total = sum(a -> sqrt(x * a), m)
end
@kernel single(x::Float64, v::Vector{Float32}) = begin
    total = sum(a -> a * 2.0f0, v; init = x)
end
# Of whole rows: no row at all is an error too, unless there is a value to start from.
@kernel over_rows(x::Float64, b::Rows) = begin
    total = sum(r -> x * sum(r), b)
end
@kernel over_first(x::Float64, b::Rows) = begin
    total = sum(r -> sqrt(x * r[1]) + sum(x * p for p in r), b)
end
@kernel over_rows_from(x::Float64, b::Rows) = begin
    total = sum(r -> x * sum(r), b; init = x) + prod(r -> x * r[1], b; init = x)
end
# Julia compares or multiplies whole rows in these. The module has the numbers of all rows
# in one array, whose largest entry or product is another value.
@kernel row_product(x::Float64, b::Rows) = begin
    total = prod(r -> x .* r, b; init = 2.0)
end
@kernel largest_row(x::Float64, b::Rows) = begin
    total = x * sum(maximum(b))
end
@kernel smallest_row(x::Float64, b::Rows) = begin
    total = x * sum(minimum(b))
end
@kernel rows_dot(x::Float64, b::Rows) = begin
    total = x * dot(b, b)
end
@kernel rows_transposed(x::Float64, b::Rows) = begin
    total = x * (b' * b)
end

@kernel counted(x::Float64, b::Rows) = begin
    z = plate(b) do y; x * count(p -> x * p > 1.0, y); end
    total = sum(z)
end
@kernel mask_count(x::Float64, mask::Vector{Bool}) = begin
    total = count(mask)
end
@kernel selected_count(x::Float64, v::Vector{Float64}) = begin
    kept = v[v .> 0.0]
    total = count(kept .> x)
end
@kernel row_counts(x::Float64, b::Vector{Vector{Bool}}) = begin
    total = plate(b) do y; count(y); end
end
@kernel selected_counts(x::Float64, b::Rows) = begin
    z = plate(b) do y
        kept = y[y .> 0.0]
        x * count(kept .> x)
    end
    total = sum(z)
end
@kernel cumulative(x::Float64, b::Rows) = begin
    z = plate(b) do y; x * sum(cumsum(y)) + sum(cumsum(y .* x)); end
    total = sum(z)
end
@kernel products(x::Float64, b::Rows) = begin
    z = plate(b) do y; dot(y, y .* x) + (y .* x)' * y + sum((y .* x) * y'); end
    total = sum(z)
end
@kernel norms(x::Float64, b::Rows) = begin
    z = plate(b) do y; x * norm(y .+ 1.0) + norm(y .* x .+ 1.0); end
    total = sum(z)
end
@kernel along(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(sum(y .* x; dims = 1)) + x * sum(sum(y; dims = 1)) + sum(zero(y .* x)); end
    total = sum(z)
end
@kernel parts(x::Float64, b::Rows) = begin
    z = plate(b) do y; isempty(y) ? x : x * sum(y[1:1]) + sum(view(y .* x, 1:1)); end
    total = sum(z)
end
@kernel chosen(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(x > 0.5 ? y .* x : y) + sum(x > 0.9 ? y : y .+ x); end
    total = sum(z)
end
# Functions without a slope at zero, of arrays that a cell makes of its row: each has storage
# past the row's end, where the row's last entry stands.
@kernel logs_of_products(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(log.(x .* (y * y'))) + sum(x ./ (y * y')) + sum(sqrt.(y * (x .* y)')); end
    total = sum(z)
end
@kernel logs_of_chosen(x::Float64, b::Rows) = begin
    z = plate(b) do y
        u = x > 0.5 ? y : y .+ 1.0
        sum(map(p -> log(x * p), u)) + sum(x ./ u) + sum((x .* u) .^ 0.5) + sum(p -> log(x * p), u; init = 0.0)
    end
    total = sum(z)
end
@kernel checked_chosen(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum([sqrt(x * p - 0.1) for p in (x > 0.5 ? y : y .+ 1.0)]); end
    total = sum(z)
end
@kernel logs_of_joined(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(log.(x .* vcat(y .* x, y))) + sum(map(p -> log(x * p), y[1:end])) + sum(log.(x .* hcat(y, y))); end
    total = sum(z)
end
# A row beside a whole vector, in a call that reads both as arrays: Julia repeats a single
# entry and refuses other lengths.
@traceable scaled(p, q, c) = p * q * c[1]
@kernel beside(x::Float64, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, Ref(w)) do y, u; g = (p, q) -> p * q * x; sum(g.(y, u)) + length(g.(y, u)) * x; end
    total = sum(z)
end
@kernel beside_named(x::Float64, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, Ref(w)) do y, u; sum(scaled.(y, u, Ref([x, 1.0]))); end
    total = sum(z)
end
# Past the end of its row a running sum stays at its last value. Going on with the last entry
# of `[3.0, -2.0]`, it would turn negative.
@kernel roots_of_running(x::Float64, b::Rows) = begin
    z = plate(b) do y
        u = x > 0.5 ? cumsum(y) : y
        sum(sqrt.(x .* cumsum(y))) + sum(map(p -> log(x * p), cumsum(cumsum(y)))) + sum((x .* u) .^ 0.5)
    end
    total = sum(z)
end
# Where the last of the joined vectors is empty, the entry before it stands past the end.
@kernel joined_last(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(x ./ vcat(x, y)) + sum(map(p -> log(x * p), vcat(1.0, x, y))); end
    total = sum(z)
end
@kernel running_beside(x::Float64, b::Rows, w::Vector{Float64}) = begin
    z = plate(b, Ref(w)) do y, u; sum(cumsum(y) .* u .* x) + sum(cumsum(y .* x) .+ u); end
    total = sum(z)
end
@kernel selected_beside(x::Float64, t::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    g = (p, q) -> p * q * x
    total = sum(g.(v[[t * i > 1.0 for i in 1:length(v)]], w))
end

const CASES = NamedTuple[]
add(kernel, name, args; grad = true) = push!(CASES, (; kernel, name, grad, args = (; x = 0.7, args...)))
add(mask_count, "data mask", (; mask = Bool[true, false, true]); grad = false)
add(selected_count, "computed mask", (; v = [1.0, -2.0, 0.4, 2.0]); grad = false)
add(selected_count, "empty selection", (; v = [-1.0]); grad = false)
add(row_counts, "ragged masks", (; b = [Bool[true, true, false], Bool[true], Bool[]]); grad = false)
add(selected_counts, "count a selection in each row", (; b = [[1.0, -2.0, 0.4, 2.0], [2.0], [-1.0], Float64[]]))
for (name, b) in (("full rows", [[1.0, 2.0, 3.0], [2.0]]), ("an empty row", [[1.0, 2.0, 3.0], [2.0], Float64[]])),
    kernel in (:summed, :summed_from, :multiplied, :multiplied_from, :largest, :known, :dotted,
               :counted, :cumulative, :products, :norms, :along, :parts, :chosen)
    add(getfield(@__MODULE__, kernel), "$kernel, $name", (; b))
end
for kernel in (:masked, :masked_product, :guarded), (n, t) in ((0, 0.1), (1, 0.4), (2, 0.6))
    add(getfield(@__MODULE__, kernel), "$kernel, $n selected", (; t, v = [0.0, 1.0, 2.0]))
end
for (name, b) in (("rows of three and one", [[1.0, 2.0, 3.0], [2.5]]), ("an empty row", [[1.0, 2.0, 3.0], [2.5], Float64[]])),
    kernel in (:logs_of_products, :logs_of_chosen, :checked_chosen, :logs_of_joined)
    add(getfield(@__MODULE__, kernel), "$kernel, $name", (; b))
end
add(roots_of_running, "roots_of_running, a falling sum", (; b = [[3.0, -2.0], [1.0, 1.0, 1.0, 1.0], [2.0], Float64[]]))
for (name, b) in (("full rows", [[1.0, 2.0, 3.0], [2.0]]), ("an empty row", [[1.0, 2.0, 3.0], [2.0], Float64[]]))
    add(joined_last, "joined_last, $name", (; b))
end
for kernel in (:beside, :beside_named, :running_beside), (name, b, w) in (
        ("one beside three", [[1.0, 2.0, 3.0], [2.0]], [1.0, 2.0, 3.0]),
        ("two beside three", [[1.0, 2.0, 3.0], [2.0, 5.0]], [1.0, 2.0, 3.0]),
        ("none beside three", [[1.0, 2.0, 3.0], Float64[]], [1.0, 2.0, 3.0]),
        ("beside one", [[1.0, 2.0, 3.0], [2.0], Float64[]], [4.0]),
        ("each one beside two", [[2.0], [3.0]], [1.0, 2.0]))
    add(getfield(@__MODULE__, kernel), "$kernel, $name", (; b, w))
end
for (n, t) in ((0, 0.1), (1, 0.4), (2, 0.6), (3, 2.0))
    add(selected_beside, "selected_beside, $n beside three", (; t, v = [2.0, 3.0, 4.0], w = [1.0, 2.0, 3.0]))
end
add(whole, "whole", (; v = [1.0, 2.0]))
add(whole, "whole, empty", (; v = Float64[]))
# The negative operand is outside the common prefix in the first case, inside it in the last.
for (name, v, w) in (("shorter selection", [2.0, -1.0, 3.0], [1.0, 4.0, -5.0]),
                     ("shorter second vector", [2.0, 1.0, 3.0], [1.0]),
                     ("nothing selected", [-1.0], [-1.0]),
                     ("empty second vector", [1.0], Float64[]),
                     ("negative product", [2.0, 3.0], [1.0, -5.0, 4.0]))
    add(map_whole, name, (; v, w))
end
add(paired_rows, "shorten both rows and lengths", (; b = [[1.0, 2.0], Float64[], [3.0]], w = [4, 5]); grad = false)
for (name, b, w) in (("ragged", [[1.0, 2.0, 3.0], [2.0], Float64[]], [1.0, 4.0]),
                     ("empty result vectors", [[1.0], Float64[]], Float64[]),
                     ("no rows", Rows(), [1.0, 4.0]))
    add(map_vector, name, (; b, w))
end
add(whole_matrix, "whole_matrix", (; m = [1.0 2.0; 3.0 4.0]))
add(whole_matrix, "whole_matrix, no rows", (; m = zeros(0, 2)))
add(whole_matrix, "whole_matrix, no columns", (; m = zeros(2, 0)))
for kernel in (:over_rows, :over_first, :over_rows_from), (name, b) in (("full rows", [[1.0, 2.0, 3.0], [2.0]]), ("no row", Vector{Float64}[]))
    add(getfield(@__MODULE__, kernel), "$kernel, $name", (; b))
end
add(single, "single", (; v = Float32[1.1, 2.2]))

@testset "jax_source refuses $f of whole rows" for (kernel, f) in (row_product => "prod", largest_row => "maximum", smallest_row => "minimum",
                                                                      rows_dot => "dot", rows_transposed => "adjoint"),
        layout in (:padded, :groups, :chains)
    message = try jax_source(kernel; have = (:x, :b), want = :total, data = (:b,), plate_layout = layout) catch e; sprint(showerror, e) end
    @test occursin("`$f` of whole rows", message)
end
@testset "jax_source: sum(f, x) and prod(f, x)" begin
    if rk_jax_available()
        jobs = [(; c..., layout) for c in CASES for layout in (:padded, :groups, :chains)]
        got = rk_jax_evaluate_cases([(; src = jax_source(j.kernel; have = keys(j.args), want = :total,
                                                         data = Base.tail(keys(j.args)), plate_layout = j.layout),
                                        args = Any[values(j.args)...], grad = j.grad, prepare = true) for j in jobs])
        errors = 0
        @testset "$(j.name), $(j.layout)" for (j, g) in zip(jobs, got)
            f(x) = prepare(j.kernel; have = keys(j.args), want = :total)(x, Base.tail(values(j.args))...)
            expected = try f(j.args.x) catch e; e end
            if expected isa Exception
                errors += 1
                message = expected isa DimensionMismatch ? "DimensionMismatch" :
                          expected isa DomainError ? "DomainError" : "reducing over an empty collection"
                @test occursin(message, sprint(showerror, expected))
                @test haskey(g, :error) && occursin(message, string(g.error))
            elseif !j.grad
                @test haskey(g, :value) && g.value == expected
                @test haskey(g, :value) && typeof(g.value) === typeof(expected)
            else
                @test haskey(g, :value) && isapprox(g.value, expected; rtol = 1e-12)
                @test haskey(g, :grad) && isapprox(only(g.grad), only(rk_fd_gradient(v -> f(v[1]), [j.args.x])); rtol = 1e-5, atol = 1e-6)
            end
        end
        @test errors == 3 * (8 + 8 + 2 + 1)
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end
end
