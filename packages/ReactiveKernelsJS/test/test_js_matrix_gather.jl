module TestJSMatrixGather
# A vector read at a matrix of positions, `x[M]`: a new matrix of the shape of
# `M`. Each kernel runs in Node and is compared with its native `prepare`.
using ReactiveKernels, Test
import ReactiveKernelsJS
using ReactiveKernels: js_source, js_run

@kernel weighted(q::Vector{Float64}, w::Matrix{Float64}, M::Matrix{Int}) = begin
    lp::Float64 = sum(w .* q[M])
end
@kernel read_at(q::Vector{Float64}, M::Matrix{Int}) = begin
    entries = q[M]
    doubled = 2 .* exp.(q)[M] .+ 1
    rows, cols = size(entries)
end
@kernel read_transposed(q::Vector{Float64}, M::Matrix{Int}, p::Vector{Int}) = begin
    across = q[M']
    row = q[p']
end
@kernel read_numbers(n::Vector{Int}, b::Vector{Bool}, M::Matrix{Int}) = begin
    numbers = n[M]
    flags = b[M]
    twice = n[n[M]]
end
@kernel read_comparison(q::Vector{Float64}, M::Matrix{Int}) = begin
    above = vec((q .> 0)[M])
end
# The result is storage of its own, and a branch reads only what it selects.
function overwritten(q, M)
    z = q[M]
    z[1, 1] = 10.0
    return sum(z) + q[M[1, 1]]
end
function guarded(q, M, read)
    total = 0.0
    if read
        z = q[M]
        for k in 1:length(z)
            total += k * z[k]
        end
    end
    return total
end
@kernel in_helpers(q::Vector{Float64}, M::Matrix{Int}, read::Bool) = begin
    fresh = overwritten(q, M)
    chosen = guarded(q, M, read)
end
@kernel only_if(q::Vector{Float64}, M::Matrix{Int}, read::Bool) = begin
    out = guarded(q, M, read)
end
@kernel at_flags(q::Vector{Float64}, M::Matrix{Bool}) = begin
    out = sum(q[M])
end
@kernel of_vectors(q::Vector{Vector{Float64}}, M::Matrix{Int}) = begin
    out = length(q[M])
end

const Q = [0.3, -0.4, 0.5, 0.7]
# 2 stands three times, and 4 nowhere.
const PLACES = [1 2 2; 3 2 1]
const SHAPES = (PLACES, [4;;], [2 3 1 4], [2; 3; 1;;], zeros(Int, 0, 3), zeros(Int, 3, 0), zeros(Int, 0, 0))

# Of one type and shape; `exp` may differ from Julia's in the last bits.
isapprox_all(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(isapprox_all, a, b))
isapprox_all(a::AbstractArray, b::AbstractArray) = eltype(a) === eltype(b) && size(a) == size(b) && isapprox(a, b; rtol = 1e-14)
isapprox_all(a, b) = typeof(a) === typeof(b) && isapprox(a, b; rtol = 1e-14)
native_error(f, args) = try f(args...); nothing catch e; string(nameof(typeof(e))) end

@testset "a vector at a matrix of positions in JavaScript" begin
    # The shape of the positions is data: longer bound ones change no code.
    entries = (:entries, :doubled, :rows, :cols)
    lines(M) = count(==('\n'), js_source(prepare(read_at; bound = (; M), want = entries)))
    @test lines(PLACES) == lines(repeat(PLACES, 20, 10))
    # A matrix of flags selects entries and is no matrix of positions.
    @test_throws ReactiveKernels.JSEmissionError js_source(at_flags)
    @test_throws ReactiveKernels.JSEmissionError js_source(of_vectors)
    cases = [
        (weighted, :lp, [(Q, 0.5 .* M .- 1, M) for M in SHAPES]),
        (read_at, entries, [(Q, M) for M in SHAPES]),
        (read_transposed, (:across, :row), [(Q, M, p) for M in SHAPES for p in ([2, 2, 4], Int[])]),
        (read_numbers, (:numbers, :flags, :twice), [([2, 4, 1, 3], [true, false, false, true], M) for M in SHAPES]),
        (read_comparison, :above, [(Q, M) for M in SHAPES]),
        (in_helpers, (:fresh, :chosen), [(Q, PLACES, true), (Q, PLACES, false)]),
        # 0, a negative number, one past the end, and any position of an empty vector.
        (weighted, :lp, [(q, zeros(size(M)), M) for (q, M) in ((Q, [1 2; 0 1]), (Q, [1 -1; 2 1]), (Q, [1 2; 5 1]), (Float64[], [1;;]))]),
        (weighted, :lp, [(Q, zeros(2, 2), PLACES)]),
        (only_if, :out, [(Q, [1 9], true), (Q, [1 9], false)]),
    ]
    sources = [js_source(kernel; want) for (kernel, want, _) in cases]
    bound = js_source(prepare(read_at; bound = (; M = PLACES), want = entries))
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
        return
    end
    for vectors in (:array, :float64array), ((kernel, want, inputs), source) in zip(cases, sources)
        f = prepare(kernel; want)
        for (given, outcome) in zip(inputs, js_run(source, :kernel, inputs; vectors))
            raised = native_error(f, given)
            @test outcome.error == raised && !outcome.inputs_mutated
            raised === nothing && @test isapprox_all(outcome.value, f(given...))
        end
    end
    message = only(js_run(sources[1], :kernel, [(Q, zeros(2, 2), [1 2; 5 1])])).message
    @test occursin("4-element array at index [[1 2; 5 1]]", message)
    @test isapprox_all(only(js_run(bound, :kernel, [(Q,)])).value, prepare(read_at; want = entries)(Q, PLACES))
end
end
