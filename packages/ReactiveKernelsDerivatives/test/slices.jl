# More loops and scans over the rows of a matrix than `columns.jl` has: with other sequences
# beside them, a vector as the carry, a part of a row, and what is refused. Against Enzyme and
# against a central difference.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme, ReactiveKernelsJS
isdefined(@__MODULE__, :difference) || include("differences.jl")

module SliceKernels
using ReactiveKernels
using LogExpFunctions: logsumexp
const V, M = Vector{Float64}, Matrix{Float64}

@kernel entries(q::V, X::M, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for (row, yi) in zip(eachrow(X), y)
            s -= (yi - row[1] * q[1] - row[end] * q[end])^2 / 2
        end
        s
    end
end
# A hidden Markov model whose data stand in the rows of a matrix.
@kernel states(q::V, X::M, y::V) = begin
    start::V = -(y[1] .- q) .^ 2 ./ 2
    seen::V = scan(eachrow(X); init = start) do alpha, row
        next = logsumexp(alpha) .- row[1] .* q .+ row[end] .* alpha
        (next, logsumexp(next))
    end
    lp::Float64 = sum(seen)
end
@kernel two_sequences(q::V, X::M, y::V) = begin
    levels = scan(y, eachrow(X); init = q[1]) do level, yt, row
        new = q[end] * level + sum(row) * yt
        (new, sin(new) - level)
    end
    lp::Float64 = sum(levels)
end
@kernel part_of_a_row(q::V, X::M, y::V) = begin
    lp::Float64 = begin
        s = 0.0
        for row in eachrow(X)
            n = length(row)
            s += sum(row[1:n] .* q) * q[1]
        end
        s
    end
end
@kernel rows32(q::Vector{Float32}, X::Matrix{Float32}) = begin
    lp::Float32 = begin
        s = 0.0f0
        for row in eachrow(X)
            s += sum(row .* q)^2
        end
        s
    end
end

# A row or a column that a pass hands on is read in the next one.
@kernel carries_a_row(q::V, X::M) = begin
    lp::Float64 = begin
        A, last, s = X .* q[1], X[1, :], 0.0
        for row in eachrow(A)
            s += sum(last .* row) * q[end]
            last = row
        end
        s + sum(abs2, last)
    end
end
@kernel carries_a_column(q::V, X::M) = begin
    lp::Float64 = begin
        A, last, s = X .* q[1], X[:, 1], 0.0
        for column in eachcol(A)
            s += sum(last .* column) * q[end]
            last = column
        end
        s + sum(abs2, last)
    end
end
@kernel carries_some_rows(q::V, X::M) = begin
    lp::Float64 = begin
        A, last = X .* q[1], X[1, :]
        for row in eachrow(A)
            if row[1] > 0
                last = row
            end
        end
        sum(last)
    end
end
end
const SK = SliceKernels

slices_inputs(n, m) = ([0.3 - 0.4j for j in 1:m], [sin(1.3i) + 0.2j for i in 1:n, j in 1:m], [cos(0.7i) for i in 1:max(n, 1)])
slices_central(f, args, k; h = 1e-5) = map(LinearIndices(args[k])) do i
    moved(h) = (x = copy(args[k]); x[i] += h; f(args[1:k-1]..., x, args[k+1:end]...))
    (moved(h) - moved(-h)) / 2h
end
slices_near(a, b, tolerance) = size(a) == size(b) && all(abs.(a .- b) .<= tolerance .* (1 .+ abs.(b)))
slices_bytes(f::F, args) where {F} = (f(args...); f(args...); @allocated f(args...))

@testset "slices: $name, in $active" for name in (:entries, :states, :two_sequences, :part_of_a_row, :carries_a_row, :carries_a_column),
        active in (:q, :X, :y)
    kernel = getfield(SK, name)
    active === :y && name in (:part_of_a_row, :carries_a_row, :carries_a_column) && continue
    g = gradient_kernel(kernel; active, want = :lp)
    ours, density = prepare(g), prepare(extract(kernel; want = :lp))
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active, want = :lp)
    at = findfirst(==(active), (:q, :X, :y))
    for n in (0, 1, 2, 5), m in (1, 3)
        # Two sequences have one length, and a first row is there to start from.
        name in (:two_sequences, :carries_a_row) && n == 0 && continue
        args = slices_inputs(n, m)[1:length(kernel.have_names)]
        value, slope = ours(args...)
        reference, slopes = enzyme(args...)
        @test slices_near(value, density(args...), 1e-13)
        @test slices_near(value, reference, 1e-13)
        true_ones = slices_central(density, args, at)
        @test slices_near(slope, true_ones, 1e-6)
        like_enzyme((slope,), (slopes,), (true_ones,); known = 1e-6)
        reused = prepare_nonallocating(g, args...)
        again, slopes = reused(args...)
        @test slices_near(again, value, 1e-13) && slices_near(slopes, slope, 1e-12)
        @test slices_bytes(reused, args) == 0
    end
end

@testset "slices: 32 bits, a `NaN` and other lengths" begin
    of(kernel, active = :q) = prepare(gradient_kernel(kernel; active, want = :lp))
    value, slope = of(SK.rows32)(Float32[1, 2], Float32[1 0; 0 3])
    @test (value, slope) isa Tuple{Float32,Vector{Float32}}
    @test value == 37 && slope == Float32[2, 36]
    # The slope of a row is `(yi - row * q) * q`, and one row with a `NaN` leaves the others alone.
    value, slope = of(SK.entries, :X)([1.0, 2.0], [3.0 4.0; NaN 1.0], [0.0, 0.0])
    @test isnan(value) && slope[1, :] == [-11.0, -22.0] && all(isnan, slope[2, :])
    @test_throws DimensionMismatch of(SK.two_sequences)([1.0, 2.0], [3.0 4.0], [0.0, 1.0])
end

@testset "slices: a row that only one arm of a branch hands on is refused" begin
    @test_throws "after one arm of a branch" gradient_kernel(SK.carries_some_rows; active = :q, want = :lp)
end

@testset "slices: JavaScript, $name in $active" for name in (:entries, :states, :two_sequences), active in (:q, :X)
    g = gradient_kernel(getfield(SK, name); active, want = :lp)
    if name === :states
        # The printer has no `logsumexp` of a vector that is part of a matrix.
        @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(g; name = :f)
    elseif ReactiveKernelsJS.default_node() !== nothing
        args = slices_inputs(4, 3)
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        here = prepare(g)(args...)
        @test first(there) ≈ first(here) && last(there) ≈ last(here)
    end
end
