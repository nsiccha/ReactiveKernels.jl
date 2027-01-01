# More loops and scans over the rows of a matrix than `columns.jl` has: with other sequences
# beside them, a vector as the carry, a part of a row, and what is refused. Against Enzyme and
# against a central difference.

using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
import Enzyme, ReactiveKernelsJS
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

module SliceKernels
using ReactiveKernels
using LogExpFunctions: logsumexp
using LinearAlgebra: dot
const V, M = Vector{Float64}, Matrix{Float64}

# Parts of an array that keep the numbers their entries have in it: the first row of `view(X, Base.IdentityUnitRange(2:3), :)` is its row 2.
@kernel numbered_rows(X::M) = begin lp::Float64 = sum(view(X, Base.IdentityUnitRange(2:3), :)) end
@kernel numbered_block(X::M) = begin
    lp::Float64 = 3.0 * sum(view(X, Base.IdentityUnitRange(2:4), Base.IdentityUnitRange(2:2))) + sum(view(X, 2:3, 3)) * X[1, 1]
end
# The slope for `X` is the part itself, for a whole column and for a whole row.
@kernel numbered_factor(X::M, w::V) = begin
    part = view(w, Base.IdentityUnitRange(2:4))
    lp::Float64 = dot(view(X, :, 1), part) + dot(view(X, 2, :), part)
end
@kernel with_parts(X::M, w::V) = begin
    lp::Float64 = dot(view(X, :, 1), view(w, 2:4)) + dot(view(X, 2, :), view(w, 3:5))
end
@kernel numbered_entries(q::V, n::Int) = begin
    part = view(q, Base.IdentityUnitRange(2:4))
    lp::Float64 = begin
        s = 0.0
        for i in 2:n
            s += part[i]^2
        end
        s
    end
end
@kernel over_a_numbered_part(q::V) = begin
    lp::Float64 = begin
        s = 0.0
        for v in view(q, Base.IdentityUnitRange(2:4))
            s += v^2
        end
        s
    end
end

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
# As in a hidden Markov model with inputs: both halves of a row come from `q`, and how many rows there
# are is known only through a `logsumexp` along an axis.
@kernel scaled_rows(q::V, X::M, y::V) = begin
    A::M = X .* q'
    R::M = hcat(A .- vec(logsumexp(A; dims = 2)), y .- A)
    seen::V = scan(eachrow(R); init = q .* 1.0) do alpha, row
        K = length(row) ÷ 2
        next = logsumexp(alpha .+ row[1:K]) .+ row[K+1:2K]
        (next, logsumexp(next))
    end
    lp::Float64 = seen[end] + sum(seen)
end
# The rows of a product whose sizes are checked, divided by their sums.
@kernel shares_of_rows(q::V, X::M, y::V) = begin
    lp::Float64 = begin
        A = abs2.(X .* q') .+ 1
        s = 0.0
        for row in eachrow(A ./ sum(A; dims = 2) .* y)
            s += sum(abs2, row) * q[1]
        end
        for column in eachcol(A ./ maximum(A; dims = 1))
            s += column[1] * column[end]
        end
        s
    end
end
# `permutedims(q)` is a matrix with one row, which a dot repeats beside a larger one.
@kernel row_of_a_vector(q::V, X::M, y::V) = begin
    A::M = permutedims(q .^ 2) .* X .+ y
    B::M = vcat(permutedims(q), A) .* permutedims(q .+ 1.0)
    lp::Float64 = sum(abs2, A) + sum(B) + sum(permutedims(q) .* permutedims(q))
end
# A dot with a tuple has as many rows as the tuple has parts.
@kernel rows_by_a_tuple(q::V, X::M) = begin
    sums::M = sum(X; dims = 1)
    lp::Float64 = sum(abs2, vcat(sums .* (1.0, 2.0), permutedims(vec(sums)) .* (2.0, 3.0), X .* q'))
end
# Here the values say how many rows there are.
@kernel rows_by_their_sums(q::V, X::M) = begin
    lp::Float64 = begin
        A = X .* q'
        s = 0.0
        for row in eachrow(A[vec(sum(A; dims = 2)) .> 0, :])
            s += sum(row)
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
slices_bytes(f, args) = kept_bytes(f, args...)

@testset "slices: $name, in $active" for name in (:entries, :states, :two_sequences, :part_of_a_row, :scaled_rows, :shares_of_rows,
            :row_of_a_vector, :carries_a_row, :carries_a_column),
        active in (:q, :X, :y)
    kernel = getfield(SK, name)
    active === :y && name in (:part_of_a_row, :carries_a_row, :carries_a_column) && continue
    g = gradient_kernel(kernel; active, want = :lp)
    ours, density = prepare(g), prepare(extract(kernel; want = :lp))
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active, want = :lp)
    at = findfirst(==(active), (:q, :X, :y))
    for n in (0, 1, 2, 5), m in (1, 3)
        # Two sequences have one length, and a first row is there to start from.
        # And one number for each row, where a matrix has none, is of another size.
        name in (:two_sequences, :scaled_rows, :shares_of_rows, :row_of_a_vector, :carries_a_row) && n == 0 && continue
        args = slices_inputs(n, m)[1:length(kernel.have_names)]
        value, slope = ours(args...)
        theirs = ask_enzyme(enzyme, args...)
        @test slices_near(value, density(args...), 1e-13)
        theirs === nothing || @test slices_near(value, first(theirs), 1e-13)
        true_ones = slices_central(density, args, at)
        @test slices_near(slope, true_ones, 1e-6)
        theirs === nothing || like_enzyme((slope,), (last(theirs),), (true_ones,); known = 1e-6)
        reused = prepare_nonallocating(g, args...)
        again, slopes = reused(args...)
        @test slices_near(again, value, 1e-13) && slices_near(slopes, slope, 1e-12)
        # `permutedims(q)` of an input costs a header of 96 bytes in the core, in the density too.
        @test slices_bytes(reused, args) == 0 || name === :row_of_a_vector && slices_bytes(prepare_nonallocating(extract(kernel; want = :lp), args...), args) > 0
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
    @test_throws DimensionMismatch of(SK.row_of_a_vector)([1.0, 2.0], zeros(0, 2), [0.5])
    @test_throws DimensionMismatch of(SK.two_sequences)([1.0, 2.0], [3.0 4.0], [0.0, 1.0])
end

@testset "slices: a dot with a tuple gives a row more rows" begin
    q, X = [0.5, -0.25], [1.0 2.0; 3.0 4.0; 5.0 6.0]
    value, slope = prepare(gradient_kernel(SK.rows_by_a_tuple; active = :q, want = :lp))(q, X)
    @test value ≈ prepare(extract(SK.rows_by_a_tuple; want = :lp))(q, X) ≈ 18 * (81 + 144) + sum(abs2, X .* q')
    @test slope == [35.0, -28.0]
end

@testset "slices: rows that the values choose are refused" begin
    @test_throws "number of passes depends" gradient_kernel(SK.rows_by_their_sums; active = :q, want = :lp)
end

# A wrong row shows with and without `--check-bounds=yes`: as an error, and as another slope.
@testset "slices: a part whose entries keep their numbers" begin
    X = [0.3 1.1 -0.4; 0.7 -0.2 0.9; 1.3 0.5 -0.8; 0.1 0.6 0.2]
    value, slope = prepare(gradient_kernel(SK.numbered_rows; active = :X, want = :lp))(X)
    @test value ≈ sum(X[2:3, :]) && slope == [0 0 0; 1 1 1; 1 1 1; 0 0 0]
    value, slope = prepare(gradient_kernel(SK.numbered_block; active = :X, want = :lp))(X)
    @test value ≈ 3 * sum(X[2:4, 2]) + sum(X[2:3, 3]) * X[1, 1]
    @test slope ≈ [sum(X[2:3, 3]) 0 0; 0 3 X[1, 1]; 0 3 X[1, 1]; 0 3 0]
    X, w = X[1:3, :], [0.5, 1.5, -2.0, 0.25, 9.0]
    value, slope = prepare(gradient_kernel(SK.numbered_factor; active = :X, want = :lp))(X, w)
    @test value ≈ sum(X[:, 1] .* w[2:4]) + sum(X[2, :] .* w[2:4])
    @test slope ≈ [1.5 0 0; -0.5 -2.0 0.25; 0.25 0 0]
    for kernel in (SK.numbered_entries, SK.over_a_numbered_part)
        @test_throws "does not have the number 1" gradient_kernel(kernel; active = :q, want = :lp)
    end
end

@testset "slices: a row that only one arm of a branch hands on is refused" begin
    @test_throws "after one arm of a branch" gradient_kernel(SK.carries_some_rows; active = :q, want = :lp)
end

@testset "slices: JavaScript, a part as the slope of a column and of a row" begin
    # JavaScript has no `dot` of two parts, so it gets the slope alone.
    slope = extract(gradient_kernel(SK.with_parts; active = :X, want = :lp); want = :X_bar)
    args = ([0.1i + j for i in 1:3, j in 1:3], [0.5, 1.5, -2.0, 0.25, 9.0])
    here = prepare(slope)(args...)
    @test here ≈ [1.5 0 0; -4.0 0.25 9.0; 0.25 0 0]
    if ReactiveKernelsJS.default_node() !== nothing
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(slope; name = :f), :f, [args])).value
        @test vec(collect(there)) ≈ vec(here)
    end
end

@testset "slices: JavaScript, $name in $active" for name in (:entries, :states, :two_sequences), active in (:q, :X)
    g = gradient_kernel(getfield(SK, name); active, want = :lp)
    if name === :states && active === :X
        # The printer has no `dot` of a column of a matrix.
        @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(g; name = :f)
    elseif ReactiveKernelsJS.default_node() !== nothing
        args = slices_inputs(4, 3)
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        here = prepare(g)(args...)
        @test first(there) ≈ first(here) && last(there) ≈ last(here)
    end
end
