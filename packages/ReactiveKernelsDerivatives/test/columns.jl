# Loops and scans over `eachcol(A)` and `eachrow(A)`. Toy data. Each gradient is compared
# with a central difference of the density and with Enzyme.

using ReactiveKernels, ReactiveKernelsDerivatives, Test, LinearAlgebra
import ReactiveKernelsJS, MutatingFunctions, Enzyme
using DifferentiationInterface: AutoEnzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :rk_wgsl_evaluate) || include(joinpath(pkgdir(ReactiveKernels), "test", "wgsl_chrome.jl"))

module ColumnLoops
import ..@both
using ReactiveKernels, LinearAlgebra
using LogExpFunctions: logsumexp
const V, M = Vector{Float64}, Matrix{Float64}
const V32, M32 = Vector{Float32}, Matrix{Float32}
@both @kernel over_columns(q::V, X::M) = begin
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
@both @kernel with_a_carry(q::V, X::M) = begin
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
@both @kernel by_number(q::V, X::M) = begin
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
@both @kernel in_an_arm(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = begin
        s = 0.0
        for (k, row) in enumerate(eachrow(A))
            s += k == 2 ? row[1]^2 * q[2] : sum(abs2, row)
        end
        s
    end
end
@both @kernel of_data(q::V, X::M) = begin
    lp::Float64 = begin
        s = 0.0
        for column in eachcol(X)
            s += sin(sum(column) * q[1]) * q[2]
        end
        s
    end
end
# A matrix that a loop of the same statement fills.
@both @kernel filled(q::V, X::M) = begin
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
@both @kernel scanned(q::V, X::M) = begin
    A = X .* q[1]
    s = scan(eachrow(A); init = 0.0) do carry, row
        next = carry * 0.5 + sum(row) * row[1]
        next, next
    end
    lp::Float64 = sum(s) * q[2]
end
@both @kernel first_and_second(q::V, X::M) = begin
    A = X .* q[1]
    rows = eachrow(A)
    lp::Float64 = sum(sin.(first(rows))) + sum(cos.(rows[2])) * q[2]
end
@both @kernel over_entries(q::V, X::M) = begin
    A = X .* q[1]
    lp::Float64 = begin
        s = 0.0
        for row in eachrow(A)
            for v in row
                s += sin(v) * q[2]
            end
        end
        s
    end
end
# In the cells of a plate: each chooses its row, and each reads an entry of one row.
@both @kernel by_the_cell(q::V, X::M) = begin
    A = X .* q[1]
    rows = eachrow(A)
    lp::Float64 = sum(plate(1:size(X, 1)) do k
        sum(sin.(rows[k])) * q[2]
    end)
end
@both @kernel one_row(q::V, X::M) = begin
    A = X .* q[1]
    row = view(A, 2, :)
    lp::Float64 = sum(plate(1:size(X, 2)) do j
        sin(row[j]) * q[2] + row[j]
    end)
end
@both @kernel by_the_cell_with_operators(q::V, X::M) = begin
    A = X .* q[1]
    rows = eachrow(A)
    lp::Float64 = sum(plate(1:size(X, 1)) do k
        sum(rows[k] .^ 2 .- 2) * q[2]
    end)
end
# The rows are data: nothing but the arrays that a pass makes would take memory.
@both @kernel by_the_cell_of_data(q::V, X::M) = begin
    rows = eachrow(X)
    lp::Float64 = sum(plate(1:size(X, 1)) do k
        sin(sum(rows[k] .* q[1])) * q[2] + sum(abs2, rows[k] .- q[1])
    end)
end
const KERNELS = (; by_the_cell, by_the_cell_with_operators, by_the_cell_of_data, one_row, over_entries, first_and_second, over_columns, with_a_carry, by_number, in_an_arm, of_data, filled, scanned)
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
# A branch hands on `eachrow(A)` or `eachrow(X)`. With `c` the gradient flows through its rows.
@kernel chosen(q::V, X::M, c::Bool) = begin
    A = X .* q[1]
    rows = c ? eachrow(A) : eachrow(X)
    lp::Float64 = sum(rows[1]) * q[2]
end
@kernel chosen_by_if(q::V, X::M, c::Bool) = begin
    A = X .* q[1]
    lp::Float64 = begin
        if c
            columns = eachcol(A)
        else
            columns = eachcol(X)
        end
        sum(columns[1]) * q[2]
    end
end
@kernel read_inside(q::V, X::M, c::Bool) = begin
    A = X .* q[1]
    lp::Float64 = begin
        if c
            rows = eachrow(A)
            s = sum(rows[1])
        else
            rows = eachrow(X)
            s = 0.0
        end
        s * q[2]
    end
end
@kernel a_tuple(q::V, X::M, c::Bool) = begin
    lp::Float64 = begin
        if c
            two = (q[1]^2, q[2])
        else
            two = (q[2], q[1])
        end
        two[1] * sin(two[2]) + X[1]
    end
end
@kernel chosen_for_a_loop(q::V, X::M, c::Bool) = begin
    A = X .* q[1]
    rows = c ? eachrow(A) : eachrow(X)
    lp::Float64 = begin
        s = 0.0
        for row in rows
            s += sum(row) * q[2]
        end
        s
    end
end
@kernel chosen_for_a_scan(q::V, X::M, c::Bool) = begin
    A = X .* q[1]
    rows = c ? eachrow(A) : eachrow(X)
    s = scan(rows; init = 0.0) do carry, row
        next = carry + sum(row)
        next, next
    end
    lp::Float64 = sum(s) * q[2]
end
@kernel chosen_for_a_plate(q::V, X::M, c::Bool) = begin
    A = X .* q[1]
    rows = c ? eachrow(A) : eachrow(X)
    lp::Float64 = sum(plate(rows) do row
        sum(row)
    end) * q[2]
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
    for args in (input(5, 4), input(2, 1), input(name in (:first_and_second, :one_row) ? 2 : 0, 3), input(3, 60))
        value, slope = prepare(g)(args...)
        @test value ≈ f(args...)
        like_enzyme((slope,), (theirs(args...)[2],), (difference(f, args, 1),); known = 1e-6)
        reusing(args...); reusing(args...)
        @test allocated(reusing, args) == 0
        @test close_to(reusing(args...)[2], slope; tolerance = 1e-13)
    end
    # The printer has no `logsumexp` of a row, no `eachrow`, which `first(rows)` counts, and
    # no `row[1:n]`, which the plate over the entries of a row reads.
    if name in (:with_a_carry, :first_and_second, :one_row)
        @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(g; name = :f)
    elseif ReactiveKernelsJS.default_node() !== nothing
        args = input(4, 3)
        there = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [args])).value
        @test first(there) ≈ f(args...) && last(there) ≈ prepare(g)(args...)[2]
    end
    # That of WebGPU has no `sum` of a row.
    args = input(4, 3)
    g32, args32 = gradient_kernel(getglobal(ColumnLoops, Symbol(name, 32)); active = :q, want = :lp), map(x -> Float32.(x), args)
    if !(name in (:first_and_second, :in_an_arm, :by_the_cell, :by_the_cell_with_operators, :over_entries, :one_row))
        @test_throws WGSLEmissionError wgsl_source(g32, args32...)
    else
        source = wgsl_source(g32, args32...)
        if rk_wgsl_available(source)
            got = rk_wgsl_evaluate(source, (; q = args32[1], X = args32[2]), 1)
            @test all(iszero, got["failures"]) && isapprox(only(got["lp"]), f(args...); rtol = 1e-4) &&
                isapprox(Float32.(vec(got["q_bar"])), prepare(g)(args...)[2]; rtol = 1e-4)
        else
            @warn "no Chrome with WebGPU: the shader was printed and did not run"
            @test_broken false
        end
    end
end
@testset "rows that a branch sets and nobody reads after it" begin
    g = prepare(gradient_kernel(ColumnLoops.read_inside; active = :q))
    @test g([0.5, 2.0], [1.0 2; 3 4], true) == (3, [6, 1.5]) && g([0.5, 2.0], [1.0 2; 3 4], false) == (0, [0, 0])
    g = prepare(gradient_kernel(ColumnLoops.a_tuple; active = :q))
    @test g([0.5, 2.0], [1.0;;], true)[2] ≈ [sin(2), 0.25cos(2)] && g([0.5, 2.0], [1.0;;], false)[2] ≈ [2cos(0.5), sin(0.5)]
end
@testset "rows of the matrix in `active`" begin
    A = [1.0 2 3; -4 5 6]
    @test prepare(gradient_kernel(ColumnLoops.of_the_matrix; active = :A))(A) == (92, [12 13 12; 14 15 14])
end
const CHOSEN = r"a branch that gives a (Row|Column)Slices"
@testset "columns and rows, refused: $name" for (name, why) in (:writes_an_entry => "a write into `row`",
        :writes_a_row => r"a write into `row`|`row \.= q\[2\]`", :writes_the_matrix => "a write into `A`", :dotted => "one at a time", :handed_on => "one at a time",
        :chosen => CHOSEN, :chosen_by_if => CHOSEN, :chosen_for_a_loop => CHOSEN, :chosen_for_a_scan => CHOSEN, :chosen_for_a_plate => CHOSEN)
    @test_throws GradientError gradient_kernel(getglobal(ColumnLoops, name); active = :q, want = :lp)
    @test_throws why gradient_kernel(getglobal(ColumnLoops, name); active = :q, want = :lp)
end
@testset "a loop over cells is marked for vector instructions unless it uses memory" begin
    D = ReactiveKernelsDerivatives
    loop(steps...) = Expr(:for, :(k = 1:n), Expr(:block, steps..., D.SIMD))
    keeps(step) = D.marked(loop(step)) == loop(step)
    missing_there = Expr(:call, GlobalRef(Base, :!), :(there[k]))
    @test keeps(:(s = s + x[k])) && keeps(:(s = s + $(missing_there))) && keeps(Expr(:call, !, :(there[k])))
    @test !keeps(:(x[k] = s)) && !keeps(:(x[k] += s)) && !keeps(:(s = sum(sin.(row)))) && !keeps(Expr(:call, Symbol(".*"), :row, :w))
    @test !keeps(Expr(:call, GlobalRef(Base, :copy), :row)) && !keeps(:(s = s + sum(copy(row))))
    @test !keeps(Expr(:call, GlobalRef(D, :add_at!), :x, :s, :k, :(:))) && !keeps(Expr(:call, D.add_at!, :x, :s, :k, :(:)))
end
# The number of passes comes from the size of an array that is given its size as numbers or as a tuple.
module SizesInATuple
using ReactiveKernels
const V = Vector{Float64}
const SIZED = (by_colon = :(reshape(x[x .> q[1]], :, 1)), colon_in_tuple = :(reshape(x[x .> q[1]], (:, 1))), zeros_by_tuple = :(zeros((round(Int, q[1]), 1))),
    fill_by_tuple = :(fill(1.0, (round(Int, q[1]), 1))), fixed = :(reshape(x .* q[1], (:, 1))), fixed_by_length = :(zeros((length(x), 1))))
for (name, array) in pairs(SIZED)
    @eval @kernel $name(q::V, x::V) = begin
        lp::Float64 = begin
            r = $array
            s = 0.0
            for i in 1:size(r, 1)
                s += q[1] * i
            end
            s
        end
    end
end
end
@testset "a number of passes from a size in a tuple: $name" for name in keys(SizesInATuple.SIZED)
    kernel = getglobal(SizesInATuple, name)
    if startswith(string(name), "fixed")
        @test prepare(gradient_kernel(kernel; active = :q, want = :lp))([2.0], [1.0, 2, 3]) == (12.0, [6.0])
    else
        @test_throws "number of passes depends" gradient_kernel(kernel; active = :q, want = :lp)
    end
end
# A loop over rows that carries a vector from one pass to the next.
module RowsAndACarriedVector
using ReactiveKernels, LinearAlgebra
const V, M = Vector{Float64}, Matrix{Float64}
# After the first pass `x` is a row of `A`, and `x .= …` writes into `A`. The core takes that
# only of a matrix that the same statement makes.
@kernel becomes_a_row(q::V, X::M, w::V) = begin
    lp::Float64 = begin
        A = X .* q[1]
        x = copy(w)
        s = 0.0
        for row in eachrow(A)
            x .= 2 .* x
            s += sum(x)
            x = row
        end
        s + sum(A)
    end
end
@kernel follows_the_rows(q::V, X::M, w::V) = begin
    A = X .* q[1]
    lp::Float64 = begin
        x = copy(w)
        s = 0.0
        for row in eachrow(A)
            x = 0.5 .* x .+ row
            s += sum(sin.(x))
        end
        s
    end
end
# Each pass reads the row of the pass before.
@kernel hands_on_its_row(q::V, X::M, w::V) = begin
    A = X .* q[1]
    lp::Float64 = begin
        before = copy(w)
        s = 0.0
        for row in eachrow(A)
            s += dot(before, row) * q[2]
            before = row
        end
        s + sum(abs2, before)
    end
end
end
# Enzyme's slope, or `NaN` in the shape of `like` where Enzyme throws, which `like_enzyme` counts as wrong:
# in `hands_on_its_row` the vector that is carried is an array first and then a row of one.
function slope_or_nan(theirs, args, like)
    try
        theirs(args...)[2]
    catch e
        e isa Enzyme.Compiler.IllegalTypeAnalysisException || rethrow()
        println("  Enzyme throws in \"", Test.get_testset().description, "\", ", size(args[2]), ": ", first(split(sprint(showerror, e), '\n')))
        fill(NaN, size(like))
    end
end
# The slopes by hand.
function slope_of_follows(q, X, w)
    x, d, s = copy(w), zero(w), 0.0
    for row in eachrow(X)
        x, d = 0.5 .* x .+ q[1] .* row, 0.5 .* d .+ row
        s += sum(cos.(x) .* d)
    end
    [s, 0.0]
end
function slope_of_hands_on(q, X, w)
    n = size(X, 1)
    n == 0 && return [0.0, 0.0]
    first_one, others = dot(w, X[1, :]), sum(dot(X[k-1, :], X[k, :]) for k in 2:n; init = 0.0)
    [q[2] * (first_one + 2q[1] * others) + 2q[1] * sum(abs2, X[n, :]), q[1] * first_one + q[1]^2 * others]
end
@testset "rows in a loop that carries a vector" begin
    K = RowsAndACarriedVector
    @test prepare(K.becomes_a_row; want = :lp)([1.0], [1.0 2; 3 4], [1.0, 1]) == 23
    @test_throws "which another value may share" gradient_kernel(K.becomes_a_row; active = :q, want = :lp)
    X, w = Float64[sin(i + 2j) for i in 1:4, j in 1:3], [0.3, -0.1, 0.5]
    @testset "$name" for (name, by_hand) in (:follows_the_rows => slope_of_follows, :hands_on_its_row => slope_of_hands_on)
        kernel = getglobal(K, name)
        g, f = prepare(gradient_kernel(kernel; active = :q, want = :lp)), prepare(kernel; want = :lp)
        theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
        for n in (4, 1, 0)
            args = [0.7, 0.2], X[1:n, :], w
            value, slope = g(args...)
            @test value ≈ f(args...)
            like_enzyme((slope,), (slope_or_nan(theirs, args, slope),), (by_hand(args...),))
        end
        for short in ([0.3, 1.0], [0.3])    # `follows_the_rows` repeats a single entry
            name === :follows_the_rows && length(short) == 1 && continue
            @test_throws DimensionMismatch f([0.7, 0.2], X, short)
            @test_throws Union{DimensionMismatch,BoundsError} g([0.7, 0.2], X, short)
        end
    end
end
