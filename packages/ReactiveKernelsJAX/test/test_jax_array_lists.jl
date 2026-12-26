module JaxArrayListTests

# Lists of matrices, of records and of vectors that a kernel builds with a
# comprehension and reads again, and pages of a three-axis array written in a
# loop: natively and in JAX, against values by hand.

using ReactiveKernels, Test
include("jax_python.jl")

const V, M = Vector{Float64}, Matrix{Float64}

@kernel scaled_outer(x::V, c::Float64) = begin
    m = c .* (x * x')
end
@kernel matrices(x::V, factors::V, k::Int) = begin
    pages = [(x * x') .* c for c in factors]
    stacked = stack(pages)
    entries = vec(stacked)
    third = vec(stacked[:, 1, :])
    one = vec(pages[k])
    total = vec(sum(pages))
    count = length(pages)
    traces = [m[1, 1] + m[2, 2] for m in pages]
end
@kernel called(x::V, factors::V) = begin
    entries = vec(stack([scaled_outer(x, c) for c in factors]))
    mapped = vec(stack(map(c -> c .* (x * x'), factors)))
    counted = vec(stack([(x * x') .* k for k in 1:3]))
end
@kernel over_two(x::V, a::V, b::V) = begin
    blocks = stack((x * x') .* (u + v) for u in a, v in b)
    entries = vec(blocks)
    sizes = [size(blocks, 1), size(blocks, 2), size(blocks, 3), size(blocks, 4)]
end
@kernel array_of_matrices(x::V, a::V, b::V) = begin
    blocks = [(x * x') .* (u + v) for u in a, v in b]
    y = blocks[1, 2]
end
@kernel objective(x::V, factors::V) = begin
    pages = stack([(x * x') .* c for c in factors])
    y = sum(abs2, pages)
end
@kernel written(x::V, factors::V) = begin
    pages = let out = zeros(length(x), length(x), length(factors))
        for k in eachindex(factors)
            out[:, :, k] = (x * x') .* factors[k]
        end
        out
    end
    entries = vec(pages)
    across = vec(pages[end, :, :])
end
@kernel bounds(v::Float64) = begin
    low = v - 1
    high = 2v
end
@kernel width_of(entry) = begin
    width = entry.high - entry.low
end
@kernel records(x::V, at::Vector{Int}) = begin
    pairs = [bounds(v) for v in x]
    chosen = pairs[at]
    together = [width_of(chosen[r]) for r in eachindex(at)]
    singly = [width_of(pairs[at[r]]) for r in eachindex(at)]
end
@kernel levels(x::V, factors::V) = begin
    along = [c .* x for c in factors]
    cells = vec([along[u][e] for e in eachindex(x), u in eachindex(factors)])
end

const X, FACTORS = [1.0, 2.0], [1.0, 10.0, 100.0]
const PAGES = cat((c .* X * X' for c in FACTORS)...; dims = 3)
const CASES = [
    (:matrices, matrices, (:entries, :third, :one, :total, :count, :traces), (X, FACTORS, 2),
        (vec(PAGES), vec(PAGES[:, 1, :]), [10.0, 20.0, 20.0, 40.0], [111.0, 222.0, 222.0, 444.0], 3, [5.0, 50.0, 500.0])),
    (:called, called, (:entries, :mapped, :counted), (X, FACTORS), (vec(PAGES), vec(PAGES), vec(cat(X * X', 2X * X', 3X * X'; dims = 3)))),
    (:over_two, over_two, (:entries, :sizes), (X, [0.0, 1.0, 2.0], [10.0, 20.0]),
        (reduce(vcat, [vec((u + v) .* X * X') for u in [0.0, 1.0, 2.0], v in [10.0, 20.0]]), [2, 2, 3, 2])),
    (:written, written, (:entries, :across), (X, FACTORS), (vec(PAGES), vec(PAGES[end, :, :]))),
    (:records, records, (:together, :singly), ([1.0, 5.0], [2, 1, 2]), ([6.0, 2.0, 6.0], [6.0, 2.0, 6.0])),
    (:levels, levels, (:cells,), (X, FACTORS), ([1.0, 2.0, 10.0, 20.0, 100.0, 200.0],))]
several(x) = x isa Tuple ? x : (x,)

@testset "lists of arrays and records, native" begin
    @testset "$name" for (name, k, want, args, expected) in CASES
        @test all(splat(≈), zip(several(prepare(k; want)(args...)), expected))
    end
end

@testset "lists of arrays and records, JAX" begin
    @test_throws "an array of arrays with 2 axes" jax_source(array_of_matrices; want = :y)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON is not set"
    else
        @testset "$name" for (name, k, want, args, expected) in CASES
            got = rk_jax_evaluate(jax_source(k; want), "kernel", args).value
            @test length(several(expected)) == length(got)
            @test all(((g, e),) -> Float64.(g) ≈ e, zip(got, expected))
        end
        # Nothing to stack is refused, as in Julia.
        @test_throws "stacking an empty collection" rk_jax_evaluate(jax_source(objective; want = :y), "kernel", (X, Float64[]))
        source = jax_source(objective; want = :y)
        (; joint_value, grad) = rk_jax_evaluate(source, "kernel", (X, FACTORS); grad = :joint)
        @test only(joint_value) ≈ sum(abs2, PAGES)
        @test Float64.(grad) ≈ [4 * v * sum(abs2, X) * sum(abs2, FACTORS) for v in X]
    end
end

end
