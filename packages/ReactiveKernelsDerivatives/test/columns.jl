# Loops and scans over `eachcol(A)` and `eachrow(A)`. Toy data. Each gradient is compared
# with a central difference of the density and with Enzyme.

using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import ReactiveKernelsJS, MutatingFunctions, Enzyme
using DifferentiationInterface: AutoEnzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")

module ColumnLoops
using ReactiveKernels, LinearAlgebra
using LogExpFunctions: logsumexp
const V, M = Vector{Float64}, Matrix{Float64}
@kernel over_columns(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = begin
        s = 0.0
        for column in eachcol(A)
            s += sum(sin.(column)) * q[2] + sum(column)^2
        end
        s
    end
end
# The way back needs the row again.
@kernel with_a_carry(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = begin
        s = 0.0
        for (row, k) in zip(eachrow(A), 1:size(A, 1))
            s = s * 0.5 + logsumexp(row) * k + dot(row, row) * s
        end
        s
    end
end
# Rows with a name, counted and read one at a time.
@kernel by_number(q::V, X::M) = begin
    A = X .* q[1]
    rows = eachrow(A)
    lp::Float64 = begin
        s = 0.0
        for k in 1:length(rows)
            s += sum(rows[k]) * q[2] + rows[k][1]^2
        end
        s
    end
end
# A row in one arm of a branch.
@kernel in_an_arm(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = begin
        s = 0.0
        for (k, row) in enumerate(eachrow(A))
            s += k == 2 ? row[1]^2 * q[2] : sum(abs2, row)
        end
        s
    end
end
@kernel of_data(q::V, X::M) = begin
    lp::Float64 = begin
        s = 0.0
        for column in eachcol(X)
            s += sin(sum(column) * q[1]) * q[2]
        end
        s
    end
end
# A matrix that a loop of the same statement fills.
@kernel filled(q::V, X::M) = begin
    lp::Float64 = begin
        A = zeros(size(X, 1), size(X, 2))
        for i in 1:size(X, 1), j in 1:size(X, 2)
            A[i, j] = X[i, j] * q[1] + q[2]
        end
        s = 0.0
        for row in eachrow(A)
            s += sum(sin.(row)) * row[1]
        end
        s
    end
end
@kernel scanned(q::V, X::M) = begin
    A = X .* q[1]
    s = scan(eachrow(A); init = 0.0) do carry, row
        next = carry * 0.5 + sum(row) * row[1]
        next, next
    end
    lp::Float64 = sum(s) * q[2]
end
@kernel first_and_second(q::V, X::M) = begin
    A = X .* q[1]
    rows = eachrow(A)
    lp::Float64 = sum(sin.(first(rows))) + sum(cos.(rows[2])) * q[2]
end
const KERNELS = (; first_and_second, over_columns, with_a_carry, by_number, in_an_arm, of_data, filled, scanned)
@kernel of_the_matrix(A::M) = begin
    lp::Float64 = begin
        s = 0.0
        for row in eachrow(A)
            s += sum(row)^2 + row[2]
        end
        s
    end
end
@kernel writes_an_entry(q::V, X::M) = begin
    lp::Float64 = begin
        A, s = X .* q[1], 0.0
        for row in eachrow(A)
            row[1] = q[2]
            s += sum(row)
        end
        s + sum(A)
    end
end
@kernel writes_a_row(q::V, X::M) = begin
    lp::Float64 = begin
        A, s = X .* q[1], 0.0
        for row in eachrow(A)
            row .= q[2]
            s += sum(row)
        end
        s + sum(A)
    end
end
@kernel writes_the_matrix(q::V, X::M) = begin
    lp::Float64 = begin
        A, s = X .* q[1], 0.0
        for row in eachrow(A)
            A[1, 1] = q[2]
            s += row[1]
        end
        s
    end
end
@kernel dotted(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = sum(sum.(eachrow(A)))
end
@kernel handed_on(q::V, X::M) = begin
    A = X .* q[1]
    rows = eachrow(A)
    lp::Float64 = sum(sum(rows))
end
end
@testset "columns and rows in a loop: $name" for (name, kernel) in pairs(ColumnLoops.KERNELS)
    g, density = gradient_kernel(kernel; active = :q, want = :lp), prepare(extract(kernel; want = :lp))
    f(args...) = density(args...)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    input(rows, columns) = ([0.3, -0.4], Float64[sin(i + 2j) for i in 1:rows, j in 1:columns])
    reusing = prepare_nonallocating(g, input(5, 4)...)
    for args in (input(5, 4), input(2, 1), input(name === :first_and_second ? 2 : 0, 3), input(3, 60))
        value, slope = prepare(g)(args...)
        @test value ≈ f(args...)
        @test close_to(slope, difference(f, args, 1); tolerance = 1e-6)
        @test close_to(slope, theirs(args...)[2]; tolerance = 1e-11)
        reusing(args...); reusing(args...)
        @test allocated(reusing, args) == 0
        @test close_to(reusing(args...)[2], slope; tolerance = 1e-13)
    end
    # The printer has no `logsumexp` of a row, and no `eachrow`, which `first(rows)` counts.
    if name in (:with_a_carry, :first_and_second)
        @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(g; name = :f)
    elseif ReactiveKernelsJS.default_node() !== nothing
        args = input(4, 3)
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        @test first(there) ≈ f(args...) && last(there) ≈ prepare(g)(args...)[2]
    end
end
@testset "rows of the matrix in `active`" begin
    A = [1.0 2 3; -4 5 6]
    @test prepare(gradient_kernel(ColumnLoops.of_the_matrix; active = :A))(A) == (92, [12 13 12; 14 15 14])
end
@testset "columns and rows, refused: $name" for (name, why) in (:writes_an_entry => "a write into `row`",
        :writes_a_row => "`row .= q[2]`", :writes_the_matrix => "a write into `A`", :dotted => "", :handed_on => "")
    @test_throws GradientError gradient_kernel(getglobal(ColumnLoops, name); active = :q, want = :lp)
    @test_throws why gradient_kernel(getglobal(ColumnLoops, name); active = :q, want = :lp)
end
