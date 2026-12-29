module CellWindowRowTests
using ReactiveKernels, Enzyme, Test
using DifferentiationInterface

const Window = ReactiveKernels._CellWindow

row_sum(w, indices) = sum(i -> sum(abs2, ReactiveKernels._lane_gathered(w, i, :)),
    indices; init=0.0)
function row_objective(data, rows, indices)
    w = Window(data, rows, (Base.OneTo(10), axes(data, 2)), true)
    row_sum(w, indices)
end

@testset "cell window row reads preserve axes, bounds and derivatives" begin
    data = reshape(collect(0.1:0.1:1.2), 3, 4)
    rows = [2, 5, 9]
    w = Window(data, rows, (Base.OneTo(10), axes(data, 2)), true)
    for (k, row) in enumerate(rows)
        @test w[row, :] == data[k, :]
        @test w[row, :] isa Vector{Float64}
        @test !Base.mightalias(w[row, :], data)
        @test ReactiveKernels._lane_gathered(w, row, :) == data[k, :]
        @test axes(w[row, :]) == axes(data[k, :])
        @test w[row, 3] == data[k, 3]
    end
    @test_throws BoundsError w[4, :]
    @test_throws BoundsError ReactiveKernels._lane_gathered(w, 4, :)
    @test_throws BoundsError w[2, 5]
    one = Window(data[2:2, :], 5, axes(w), false)
    @test one[5, :] == data[2, :]
    @test_throws BoundsError one[2, :]
    cube = reshape(collect(1.0:24.0), 3, 4, 2)
    cw = Window(cube, rows, (Base.OneTo(10), axes(cube, 2), axes(cube, 3)), true)
    @test cw[5, :, :] == cube[2, :, :]
    @test cw[5, 2, :] == cube[2, 2, :]
    @test cw[5, :, 2] == cube[2, :, 2]
    @test cw[5, 2, 2] == cube[2, 2, 2]

    indices = [9, 2, 9, 5]
    gradient = zero(data)
    original = copy(data)
    Enzyme.autodiff(Enzyme.Reverse, row_objective, Enzyme.Active,
        Enzyme.Duplicated(data, gradient), Enzyme.Const(rows), Enzyme.Const(indices))
    @test gradient ≈ 2 .* data .* [1, 1, 2]
    @test data == original
    @test row_objective(data, rows, indices) ≈ sum(abs2, data[[3, 1, 3, 2], :])
end

function gathered_objective(data, rows, indices, sorted)
    w = Window(data, rows, (Base.OneTo(20),), sorted)
    sum(abs2, w[indices])
end

@testset "window gathers preserve repeated, empty and invalid rows" begin
    data = [0.2, -0.3, 0.7]
    for (rows, sorted) in (([7, 8, 9], true), ([2, 5, 9], true),
                           ([9, 2, 5], false))
        w = Window(data, rows, (Base.OneTo(20),), sorted)
        indices = rows[[3, 1, 3, 2]]
        @test w[indices] == data[[3, 1, 3, 2]]
        @test isempty(w[Int[]])
        @test_throws BoundsError w[[first(rows), 20]]
        gradient = zero(data)
        Enzyme.autodiff(Enzyme.Reverse, gathered_objective, Enzyme.Active,
            Enzyme.Duplicated(data, gradient), Enzyme.Const(rows),
            Enzyme.Const(indices), Enzyme.Const(sorted))
        @test gradient ≈ 2 .* data .* [1, 1, 2]
        @test data == [0.2, -0.3, 0.7]
    end
    empty = Window(Float64[], Int[], (Base.OneTo(20),), true)
    @test isempty(empty[Int[]])
    @test_throws BoundsError empty[[1]]
end

# Increasing rows, one block, another order, repeated rows, and rows far apart:
# more of them than are searched one by one (`_CELL_SCANNED_ROWS`).
const ROW_ORDERS = (collect(3:2:101), collect(11:60), [collect(60:-1:36); collect(1:25)],
    [mod(7k, 31) + 1 for k in 1:50], [mod(7919k, 100_003) + 1 for k in 1:50])
scanned(rows, asked) = Int[findfirst(==(row), rows) for row in asked]

@testset "the positions of a cell's rows are those that a scan finds" begin
    for all_rows in ROW_ORDERS, n in (1, 2, 16, 17, 50)
        rows = all_rows[1:n]
        for asked in (rows, reverse(rows), rows[[n, 1, n]], Int[], (rows[n],), view(rows, 1:n))
            @test ReactiveKernels._cell_row_positions(rows, asked, identity, false) == scanned(rows, asked)
            @test ReactiveKernels._cell_row_positions(rows, asked, identity, false, 4) == scanned(rows, asked) .+ 4
        end
        for missing_row in (typemin(Int), 0, 200_000, typemax(Int))
            err = @test_throws BoundsError ReactiveKernels._cell_row_positions(rows, [rows[1], missing_row], identity, false)
            @test err.value.a == rows && err.value.i == missing_row
        end
        @test ReactiveKernels._cell_union_rows(rows) == unique(rows)
        @test ReactiveKernels._cell_union_rows(rows, copy(rows), rows) == unique(rows)
        @test ReactiveKernels._cell_union_rows(rows, reverse(rows)) == unique([rows; reverse(rows)])
        @test ReactiveKernels._cell_union_rows(rows, 7) == unique([rows; 7])
    end
    # Rows at both ends of `Int`, in a table and in sorted order.
    for rows in (collect(typemax(Int):-1:typemax(Int)-16), collect(typemin(Int)+16:-1:typemin(Int)),
                 [typemax(Int); collect(1:16); typemin(Int)])
        asked = [rows[1], rows[end], rows[2]]
        @test ReactiveKernels._cell_row_positions(rows, asked, identity, false) == [1, length(rows), 2]
        @test_throws BoundsError ReactiveKernels._cell_row_positions(rows, [rows[1], 0], identity, false)
        @test ReactiveKernels._cell_union_rows(rows, copy(rows)) == rows
    end
    # Of equal rows the first is found, close together and far apart.
    for step in (1, 1_000)
        rows = step .* [9; collect(16:-1:1); 9; 16]
        @test ReactiveKernels._cell_row_positions(rows, step .* [9, 16, 1], identity, false) == [1, 2, 17]
        @test ReactiveKernels._cell_union_rows(rows, copy(rows)) == unique(rows)
    end
    # The rows asked for that exist, in a new vector.
    asked = [2, 5, 9]
    @test ReactiveKernels._cell_capture_rows((Base.OneTo(9),), asked) == asked
    @test ReactiveKernels._cell_capture_rows((Base.OneTo(9),), asked) !== asked
    @test ReactiveKernels._cell_capture_rows((Base.OneTo(8),), [9, 0, 2, -1, 2]) == [2, 2]
end

@testset "a window over many rows in any order: values and slopes" begin
    for all_rows in ROW_ORDERS
        rows = unique(all_rows)
        data = [sin(1.0k) for k in eachindex(rows)]
        w = Window(data, rows, (Base.OneTo(200_000),), false)
        asked = [rows; rows[1]; rows[end:-3:1]]
        @test w[asked] == data[scanned(rows, asked)]
        @test_throws BoundsError w[[rows[1], 200_000]]
        gradient = zero(data)
        Enzyme.autodiff(Enzyme.Reverse, gathered_objective, Enzyme.Active,
            Enzyme.Duplicated(data, gradient), Enzyme.Const(rows),
            Enzyme.Const(asked), Enzyme.Const(false))
        @test gradient ≈ 2 .* data .* [count(==(row), asked) for row in rows]
    end
end

@kernel grouped_rows(groups::Vector{Vector{Int}}, y::Vector{Float64}, t::Vector{Float64}, a::Float64, b::Float64) = begin
    mu = exp.(a .+ b .* t)
    sd = 0.1 .+ 0.2 .* mu
    ll = plate(groups) do r
        sum(-0.5 .* ((y[r] .- mu[r]) ./ sd[r]) .^ 2 .- log.(sd[r]))
    end
    return ll
end
function one_group(r, y, t, a, b)
    total = 0.0
    for k in r
        mu = exp(a + b * t[k]); sd = 0.1 + 0.2 * mu
        total += -0.5 * ((y[k] - mu) / sd)^2 - log(sd)
    end
    total
end

@testset "one cell of a plate over a group of many rows in any order" begin
    y = [cos(0.3k) for k in 1:100_003]; t = [mod(k, 17) / 17 for k in 1:100_003]
    cell = prepare(plate_cell(grouped_rows, :ll; index = :i); want = :ll_cell)
    slopes(f, args...) = Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, map(Enzyme.Const, args[1:end-2])...,
        map(Enzyme.Active, args[end-1:end])...)[1][end-1:end]
    for rows in ROW_ORDERS
        groups = [Int[], rows]
        of_cell(groups, y, t, a, b) = cell(groups, y, t, a, b, 2)
        @test cell(groups, y, t, 0.1, 0.2, 2) ≈ one_group(rows, y, t, 0.1, 0.2) rtol = 1e-13
        @test collect(slopes(of_cell, groups, y, t, 0.1, 0.2)) ≈ collect(slopes(one_group, rows, y, t, 0.1, 0.2)) rtol = 1e-12
        @test cell(groups, y, t, 0.1, 0.2, 1) == 0.0
        @test_throws BoundsError cell([Int[], [rows; 100_004]], y, t, 0.1, 0.2, 2)
    end
end

@testset "repeated read-only cell rows do not allocate row copies" begin
    data = reshape(collect(0.1:0.1:1.2), 3, 4)
    w = Window(data, [2, 5, 9], (Base.OneTo(10), axes(data, 2)), true)
    short, long = fill(5, 2), fill(5, 2000)
    row_sum(w, short); row_sum(w, long)
    @test (@allocated row_sum(w, long)) <= (@allocated row_sum(w, short)) + 256
end

@kernel broadcast_rows(x::Matrix{Float64}, indices::Vector{Int}, scale::Float64) = begin
    scaled = scale .* x
    terms = plate(indices) do i
        row = scaled[i, :] .* scaled[i, :]
        row[1]
    end
    value = sum(terms)
    return value
end

@testset "prepared cell broadcasts borrow their row operands" begin
    data = reshape(collect(0.1:0.1:1.2), 3, 4)
    indices = [3, 1, 3, 2]
    spec = plate_cell(broadcast_rows, :terms; index=:cell, locality=:error)
    kernel = prepare(spec; have=(:x, :indices, :scale, :cell), want=:terms_cell,
        bound=(; x=data, indices), exemplars=(0.7, 1))
    @test occursin("_lane_gathered", string(code_expr(kernel)))
    ad = prepare_ad(kernel, AutoEnzyme(; mode=Enzyme.Reverse), 0.7, 1; active=:scale)
    for cell in eachindex(indices), scale in (-0.4, 0.7)
        expected = abs2(data[indices[cell], 1])
        value, gradient = ad_value_and_gradient(ad, scale, cell)
        @test value ≈ scale^2 * expected
        @test gradient ≈ 2scale * expected
    end
end

@kernel planned_columns(x::Vector{Float64}, group::Vector{Int},
                        w::Vector{Float64}, z::Vector{Float64},
                        rows::Vector{Int}, subject::Vector{Int}) = begin
    mu = x[group] .* w
    matrix = hcat(w, mu, z)
    terms = plate(rows) do i
        sum(abs2, matrix[i, :])
    end
end

@testset "planned row operands retain only the selected dense storage" begin
    RK = ReactiveKernels
    for data in (collect(0.1:0.1:1.2), reshape(collect(0.1:0.1:1.2), 4, 3)),
            rows in ([3, 1, 3], Int[], 2)
        borrowed = RK._cell_rows_view(data, rows)
        planned = RK._cell_plan_rows(data, rows)
        @test typeof(planned) === typeof(borrowed)
        @test axes(planned) == axes(borrowed)
        @test planned == borrowed
        @test length(parent(planned)) == length(planned)
        @test !Base.mightalias(planned, data)
    end
    allocations = Int[]
    for n in (6, 6000)
        data = (; group=repeat([1, 2], n ÷ 2), w=sin.(1:n), z=cos.(1:n),
            rows=collect(1:n), subject=[1, 1, fill(2, n-2)...])
        x = [0.2, -0.3]
        spec = plate_partition(planned_columns, :terms;
            by=:subject, index=:label, plan=:plan, locality=:error)
        kernel = prepare(spec; have=(:x, :group, :w, :z, :rows, :subject, :label, :plan),
            want=:partition_total, bound=data, exemplars=(x, 1, nothing))
        plan = partition_plan(kernel, x, 1, nothing)
        ad = prepare_ad(kernel, AutoEnzyme(; mode=Enzyme.Reverse), x, 1, plan; active=:x)
        gradient = zero(x)
        for scale in (1.0, -0.7)
            point = scale .* x
            value, _ = ad_value_and_gradient!(ad, gradient, point, 1, plan)
            expected = sum(abs2, data.w[1:2]) + sum(abs2, point .* data.w[1:2]) +
                sum(abs2, data.z[1:2])
            @test value ≈ expected ≈ kernel(point, 1, plan)
            @test gradient ≈ 2 .* point .* data.w[1:2].^2
        end
        push!(allocations, @allocated ad_value_and_gradient!(ad, gradient, x, 1, plan))
    end
    @test allocations[2] <= allocations[1] + 1024
    @test allocations[2] < 6000sizeof(Float64)
end
end
