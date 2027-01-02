module PlateDirectReadsTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test
using ReactiveKernels: code_expr

# The kernel prepared both ways. The non-allocating form needs the optional
# MutatingFunctions, which RK's own runner never loads
# (test_plate_direct_reads_nonallocating.jl).
native_forms(spec, args...) =
    Base.get_extension(ReactiveKernels, :ReactiveKernelsMutatingFunctionsExt) === nothing ?
        (prepare(spec),) : (prepare(spec), prepare_nonallocating(spec, args...))
include("prepared_structure.jl")

# A plate's cells read each batched array that has exactly the plate's axes
# directly, under a check made once per call; an array that broadcasting
# extrudes (a singleton dimension) is read through Base's projection as before
# (`_plate_direct_read_loop`, snag plate-reverse-lo-31fd6869). Both loops
# compute the same values and gradients; which one runs depends only on the
# call's shapes, never on a shape seen at preparation.
@kernel direct_normal_total(mu::Vector{Float64}, s::Float64, y::Vector{Float64}) = begin
    pointwise = plate(y, mu) do yi, mi
        -0.5 * ((yi - mi) / s)^2 - log(s)
    end
    total::Float64 = sum(pointwise)
    return total
end

@kernel direct_normal_pointwise(mu::Vector{Float64}, s::Float64, y::Vector{Float64}) = begin
    pointwise = plate(y, mu) do yi, mi
        -0.5 * ((yi - mi) / s)^2 - log(s)
    end
    return pointwise
end

@kernel direct_one_total(s::Float64, y::Vector{Float64}) = begin
    pointwise = plate(y) do yi
        -0.5 * (yi / s)^2 - log(s)
    end
    total::Float64 = sum(pointwise)
    return total
end

@kernel direct_grid_total(a::Matrix{Float64}, b::Matrix{Float64}) = begin
    cells = plate(a, b) do ai, bi
        ai * bi - 0.25 * bi^2
    end
    total::Float64 = sum(cells)
    return total
end

normal_cells(mu, s, y) = @. -0.5 * ((y - mu) / s)^2 - log(s)
function normal_gradients(mu, s, y)
    r = (y .- mu) ./ s^2
    dmu = length(mu) == length(y) ? r : [sum(r)]
    ds = sum(@. (y - mu)^2 / s^3 - 1 / s)
    dmu, ds
end

@testset "plate cells read arrays of the plate's axes directly" begin
    y = collect(range(-1.0, 2.0; length = 37))
    mu = 0.3 .* y .+ 0.05 .* sin.(1:37)
    s = 0.7
    total = prepare(direct_normal_total)
    pointwise = prepare(direct_normal_pointwise)
    # The summed loop has its direct-read copy beside the loop as it is.
    program = string(code_expr(total))
    @test occursin("ReactiveKernels._plate_spans_axis", program)
    @test occursin("ReactiveKernels._plate_read", program)
    @test occursin("Base.Broadcast.preprocess", program)
    # Spanning operands: the direct loop.
    @test total(mu, s, y) ≈ sum(normal_cells(mu, s, y))
    @test pointwise(mu, s, y) ≈ normal_cells(mu, s, y)
    # A singleton location stretches over the plate: the extruded loop.
    one = [0.4]
    @test total(one, s, y) ≈ sum(normal_cells(one, s, y))
    @test pointwise(one, s, y) ≈ normal_cells(one, s, y)
    # A singleton response, stretched over the locations.
    @test total(mu, s, [0.2]) ≈ sum(normal_cells(mu, s, [0.2]))
    @test pointwise(mu, s, [0.2]) ≈ normal_cells(mu, s, [0.2])
    # Mismatched extents still throw.
    @test_throws DimensionMismatch total(mu[1:5], s, y)
    # An empty plate.
    @test total(Float64[], s, Float64[]) == 0.0
    @test pointwise(Float64[], s, Float64[]) == Float64[]
end

@testset "a plate over one batched array reads it directly in its one loop" begin
    # Its axes are the plate's, so broadcasting never extrudes it: no check
    # and no copy, and each cell recipe stays emitted once (snag
    # prepared-kernel-ae180d1a).
    y = collect(range(-1.0, 2.0; length = 41))
    s = 0.6
    one = prepare(direct_one_total)
    program = string(code_expr(one))
    @test occursin("ReactiveKernels._plate_simd_cells", program)
    @test occursin("ReactiveKernels._plate_read", program)
    @test !occursin("ReactiveKernels._plate_spans_axis", program)
    @test one(s, y) ≈ sum(@. -0.5 * (y / s)^2 - log(s))
    @test one(s, Float64[]) == 0.0
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    prepared = prepare_ad(one, backend, s, y; active = :s)
    value, ds = ad_value_and_gradient(prepared, s, y)
    @test ds ≈ sum(@. y^2 / s^3 - 1 / s)
end

@kernel sum_prefixes(rows::Vector{Vector{Float64}}) = begin
    cells = plate(rows) do row
        s = begin
            t = 0.0
            for x in row
                x > 4.0 && break
                t += x
            end
            t
        end
        s
    end
    total = sum(cells)
    total
end

@kernel sum_selected(rows::Vector{Vector{Float64}}) = begin
    cells = plate(rows) do row
        s = begin
            t = 0.0
            for x in row
                x > 4.0 && continue
                t += x
            end
            t
        end
        s
    end
    total = sum(cells)
    total
end

@testset "break and continue affect only the current plate row" begin
    for (spec, keep) in ((sum_prefixes, row -> accumulate(&, row .<= 4.0)),
                         (sum_selected, row -> row .<= 4.0))
        k = prepare(spec)
        @test occursin("ReactiveKernels._plate_read", string(code_expr(k)))
        # A value after the first skipped entry distinguishes break from continue.
        for rows in (Vector{Float64}[], [Float64[]], [[2.0, 5.0], [3.0]],
                     [[2.0, 5.0, 1.0], Float64[], [6.0, 3.0], [-1.0]])
            masks = map(keep, rows)
            expected = sum((sum(row[mask]) for (row, mask) in zip(rows, masks)); init = 0.0)
            @test k(rows) == expected
            @test only(Enzyme.gradient(Enzyme.Reverse, k, rows)) == masks
        end
        forms = map((2, 64)) do n
            rows = [fill(1.0, i == 1 ? n : 1) for i in 1:n]
            prepared_structure(code_expr(prepare(spec; exemplars = (rows,))))
        end
        @test forms[1] == forms[2]
        @test forms[1].depth >= 2
    end
end

@testset "a multi-dimensional plate over full and extruded arrays" begin
    a = reshape(collect(1.0:12.0), 3, 4) ./ 7
    b = reshape(collect(12.0:-1.0:1.0), 3, 4) ./ 5
    grid = prepare(direct_grid_total)
    cells(a, b) = @. a * b - 0.25 * b^2
    @test grid(a, b) ≈ sum(cells(a, b))
    row, column = b[1:1, :], b[:, 1:1]
    @test grid(a, row) ≈ sum(cells(a, row))
    @test grid(a, column) ≈ sum(cells(a, column))
end

# A law whose location each row reads from its group, checked once per call.
@kernel row_law(y::Float64, mu::Float64, s::Float64) = begin
    ls = log(s)
    return -ls - 0.5 * ((y - mu) / s)^2
end
@kernel row_effects(y::Vector{Float64}, x::Vector{Float64}, g::Vector{Int}, alpha, beta::Vector{Float64}, s::Float64) = begin
    cells = plate(y, x, g) do yi, xi, gi
        row_law(yi, alpha[gi] + beta[gi] * xi, s)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel row_effects_alone(g::Vector{Int}, alpha::Vector{Float64}) = begin
    cells = plate(g) do gi
        alpha[gi]^2
    end
    total::Float64 = sum(cells)
    return total
end

# A costly value per row beside a matrix is stored once and read by every column.
@kernel row_scale(Y::Matrix{Float64}, logs::Vector{Float64}) = begin
    s = exp.(logs)
    cells = plate(Y, s) do yi, si
        abs2(yi) * si
    end
    total = sum(cells)
end
@kernel column_scale(Y::Matrix{Float64}, logs::Vector{Float64}) = begin
    s = exp.(logs)
    cells = plate(Y', s) do yi, si
        abs2(yi) * si
    end
    total = sum(cells)
end
@testset "a costly value per row beside a matrix" begin
    Y, logs = [sin(i * j) for i in 1:7, j in 1:30], cos.(1:7) ./ 3
    @test occursin("_cell_array_spread_source", string(code_expr(prepare(row_scale))))
    for k in native_forms(row_scale, Y, logs)
        ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), Y, logs; active = (:Y, :logs))
        value, (dY, dl) = ad_value_and_gradient(ad, Y, logs)
        @test value ≈ sum(abs2.(Y) .* exp.(logs))
        @test dY ≈ 2 .* Y .* exp.(logs)
        @test dl ≈ vec(sum(abs2, Y; dims = 2)) .* exp.(logs)
        @test k(zeros(7, 0), logs) == 0
        @test_throws DimensionMismatch k(zeros(6, 2), logs)
    end
    @test prepare(column_scale)(permutedims(Y), logs) ≈ sum(abs2.(Y) .* exp.(logs))
end

# Cells whose index starts as the row's group and is then changed: these reads
# keep their bounds check.
@kernel row_next(g::Vector{Int}, alpha::Vector{Float64}) = begin
    cells = plate(g) do gi
        let k = gi
            k += 1
            alpha[k]
        end
    end
    total::Float64 = sum(cells)
    return total
end
@kernel row_pair(g::Vector{Int}, alpha::Vector{Float64}) = begin
    cells = plate(g) do gi
        let k = gi
            (k, m) = (k + 1, 2.0)
            m * alpha[k]
        end
    end
    total::Float64 = sum(cells)
    return total
end
# How often a program assigns each name.
function assigned_names(x, counts = Dict{Symbol,Int}())
    x isa ReactiveKernels._PlateProgram && return assigned_names(x.ast, counts)
    x isa Expr || return counts
    x.head === :(=) && x.args[1] isa Symbol && (counts[x.args[1]] = get(counts, x.args[1], 0) + 1)
    foreach(a -> assigned_names(a, counts), x.args)
    counts
end
@testset "a changed index is checked" begin
    # `k` is the row's group only where nothing else gives it a value.
    group(cell) = get(ReactiveKernels._plate_cell_definitions!(Dict{Symbol,Any}(), cell), :k, nothing)
    @test group(:(k = gi; a[k])) == :gi
    @test group(:(k = gi; a[2] = k; r.k = 1)) == :gi
    for cell in (:(k = gi; k += 1), :(k = gi; (k, m) = r), :(k = gi; (; k) = r), :(k = gi; (m, k...) = r),
                 :(k = gi; h(k) = a[k]), :(k = gi; h = k -> a[k]), :(k = gi; (function h(k) a[k] end)),
                 :(k = gi; let k = 4; a[k]; end), :(k = gi; let (; k) = r; a[k]; end),
                 :(k = gi; for k in 1:3; a[k]; end), :(k = gi; for (; k) in r; a[k]; end),
                 :(k = gi; sum(a[k] for k in 1:3)), :(k = gi; [a[k] for (m, k...) in r if m]))
        @test group(cell) === nothing
    end
    alpha = [1.0, 2.0, 3.0]
    for (spec, factor) in ((row_next, 1.0), (row_pair, 2.0)), k in native_forms(spec, [1, 2], alpha)
        @test k([1, 2], alpha) == factor * 5.0
        @test_throws BoundsError k([3, 3], alpha)
        @test_throws BoundsError k([1, 3], alpha)
    end
end

@testset "a row reads its group's entry" begin
    n, groups = 41, 6
    y, x = sin.(1:n), cos.(1:n)
    g = [mod1(5i, groups) for i in 1:n]
    alpha, beta, s = sin.(1.0:groups), cos.(1.0:groups), 0.8
    expected(y, x, g, alpha, beta, s) =
        sum((-log(s) - ((y[i] - alpha[g[i]] - beta[g[i]] * x[i]) / s)^2 / 2 for i in eachindex(y)); init = 0.0)
    k = prepare(row_effects)
    # Known types: the law's logarithm is shared, and the rows are checked once.
    typed = prepare(row_effects; exemplars = (y, x, g, alpha, beta, s))
    @test occursin("_plate_rows_inside", string(code_expr(typed)))
    @test typed(y, x, g, alpha, beta, s) ≈ expected(y, x, g, alpha, beta, s)
    longer = [0.0; alpha; 0.0]
    for a in (alpha, view(longer, 2:groups+1), view(longer, [2, 3, 4, 5, 6, 7]), Tuple(alpha))
        @test k(y, x, g, a, beta, s) ≈ expected(y, x, g, alpha, beta, s)
    end
    @test k(Float64[], Float64[], Int[], alpha, beta, s) == 0
    alone = prepare(row_effects_alone)
    @test alone(g, alpha) ≈ sum(abs2, alpha[g])
    @test alone(Int[], Float64[]) == 0
    # An index outside raises where Julia raises it: the row's argument comes
    # ahead of the law, and an earlier row's law ahead of a later row.
    for outside in (0, groups + 1, typemin(Int), typemax(Int)), at in (1, n)
        wrong = copy(g); wrong[at] = outside
        @test_throws BoundsError k(y, x, wrong, alpha, beta, s)
        @test_throws BoundsError alone(wrong, alpha)
        @test_throws (at == 1 ? BoundsError : DomainError) k(y, x, wrong, alpha, beta, -1.0)
    end
    @test_throws DomainError k(y, x, g, alpha, beta, -1.0)
    # Gradients, with the rows as arguments and bound.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for bound in (false, true)
        kernel = bound ? prepare(row_effects; bound = (; y, x, g)) : k
        args = bound ? (alpha, beta, s) : (y, x, g, alpha, beta, s)
        ad = prepare_ad(kernel, backend, args...; active = (:alpha, :beta, :s))
        value, (da, db, ds) = ad_value_and_gradient(ad, args...)
        z = [(y[i] - alpha[g[i]] - beta[g[i]] * x[i]) / s for i in 1:n]
        @test value ≈ expected(y, x, g, alpha, beta, s)
        @test da ≈ [sum(z[g.==j]) / s for j in 1:groups]
        @test db ≈ [sum((z.*x)[g.==j]) / s for j in 1:groups]
        @test ds ≈ sum(abs2, z) / s - n / s
    end
end

@kernel row_index(y::Vector{Float64}, a::Float64) = begin
    cells = plate(eachindex(y)) do i
        a * y[i] + y[i]^2
    end
    total::Float64 = sum(cells)
    return total
end
@kernel row_between(y::Vector{Float64}, from::Int, to::Int) = begin
    cells = plate(from:to) do i
        y[i]^2
    end
    total::Float64 = sum(cells)
    return total
end
@kernel row_any(y, rows) = begin
    cells = plate(rows) do i
        y[i]^2
    end
    total = sum(cells)
    return total
end
@testset "cells over a range of indices" begin
    y = sin.(1.0:37)
    for k in native_forms(row_index, y, 0.4)
        @test k(y, 0.4) ≈ sum(0.4 .* y .+ y .^ 2)
        @test k(Float64[], 0.4) == 0
    end
    for k in native_forms(row_between, y, 2, 37)
        @test k(y, 2, 37) ≈ sum(abs2, y[2:37])
        @test k(y, 50, 40) == 0
        for (from, to) in ((0, 3), (30, 38), (typemin(Int), typemin(Int) + 2))
            @test_throws BoundsError k(y, from, to)
        end
    end
    inside = ReactiveKernels._plate_rows_inside
    @test inside(y, eachindex(y)) && inside(y, 2:37) && inside(y, 50:40) && inside(view(y, 3:9), 1:7)
    @test !inside(y, 0:3) && !inside(y, 2:38) && !inside(view(y, 3:9), 1:8) && !inside(y, 1:2:9)
    # A view with axes of its own is read at its own indices, as Julia reads it.
    offset = view(y, Base.IdentityUnitRange(3:5))
    @test inside(offset, 3:5) && inside(offset, [3, 5]) && inside(offset, Int[])
    @test !inside(offset, 1:3) && !inside(offset, [1, 3]) && !inside(offset, 3:6) && !inside(offset, [6])
    reader = prepare(row_any)
    for rows in (3:5, [3, 5, 4])
        @test reader(offset, rows) ≈ sum(abs2, y[rows])
    end
    @test_throws BoundsError reader(offset, 1:3)
    @test_throws BoundsError reader(offset, [1, 3])
    # Each of the two loops assigns names of its own: the passes read a name
    # through its value only where it has one.
    program = code_expr(prepare(row_index))
    @test occursin("_plate_rows_inside", string(program))
    @test all(==(1), [count for (name, count) in assigned_names(program) if occursin("plate_value", String(name))])
end

@testset "native Reverse through the direct and the extruded loop" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    y = collect(range(-1.0, 2.0; length = 29))
    mu = 0.3 .* y .+ 0.05 .* cos.(1:29)
    s = 0.9
    for bound in (false, true)
        @testset "bound data = $bound" begin
            for location in (mu, [0.4])
                kernel = bound ? prepare(direct_normal_total; bound = (; y)) :
                    prepare(direct_normal_total)
                args = bound ? (location, s) : (location, s, y)
                prepared = prepare_ad(kernel, backend, args...; active = (:mu, :s))
                value, (dmu, ds) = ad_value_and_gradient(prepared, args...)
                expected_mu, expected_s = normal_gradients(location, s, y)
                @test value ≈ sum(normal_cells(location, s, y))
                @test dmu ≈ expected_mu
                @test ds ≈ expected_s
                # One preparation serves either shape: a call that stretches
                # the location after one that spans the plate, and back.
                other = length(location) == 1 ? mu : [0.4]
                other_args = bound ? (other, s) : (other, s, y)
                prepared_other = prepare_ad(kernel, backend, args...; active = (:mu, :s))
                value, (dmu, ds) = ad_value_and_gradient(prepared_other, other_args...)
                expected_mu, expected_s = normal_gradients(other, s, y)
                @test value ≈ sum(normal_cells(other, s, y))
                @test dmu ≈ expected_mu
                @test ds ≈ expected_s
            end
        end
    end
end

# A location computed where the plate reads it (`_CellBroadcast`): the check
# covers the arrays it is computed from, and the direct loop reads those at the
# row itself (`_plate_row_read`).
@kernel composed_total(q::Vector{Float64}, s::Float64, y::Vector{Float64}, g::Vector{Int},
                       x::Vector{Float64}, c::Vector{Float64}) = begin
    mu = q[g] .+ 0.5 .* x .+ c
    total::Float64 = sum(plate(y, mu, s) do yi, m, si
        -0.5 * ((yi - m) / si)^2 - log(si)
    end)
end
@kernel composed_one_total(q::Vector{Float64}, s::Float64, g::Vector{Int}, x::Vector{Float64},
                           c::Vector{Float64}) = begin
    mu = q[g] .+ 0.5 .* x .+ c
    total::Float64 = sum(plate(mu, s) do m, si
        -0.5 * (m / si)^2 - log(si)
    end)
end

@kernel gathered_total(q::Vector{Float64}, y::Vector{Float64}, g::Vector{Int}) = begin
    mu = q[g]
    total::Float64 = sum(plate(y, mu) do yi, m
        -0.5 * (yi - m)^2
    end)
end

@testset "a plate reads the arrays of a composed column at the row" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    rows, groups, s = 37, 5, 0.7
    g = mod1.(1:rows, groups)
    q = [0.3, -0.2, 0.9, 1.4, -0.6]
    y, x, c = sin.(1:rows), cos.(0.3 .* (1:rows)), 0.01 .* collect(1:rows)
    # Every array spans the rows; one or two have one entry for all of them.
    cases = ((x, c), (x, [0.25]), ([0.4], c), ([0.4], [0.25]))
    for kernel in native_forms(composed_total, q, s, y, g, x, c)
        program = string(code_expr(kernel))
        @test occursin("ReactiveKernels._plate_spans_axis", program)
        prepared = prepare_ad(kernel, backend, q, s, y, g, x, c; active = (:q, :s, :c))
        for (xs, cs) in cases, n in (rows, 1)
            ys, gs = y[1:n], g[1:n]
            args = (q, s, ys, gs, length(xs) == 1 ? xs : xs[1:n], length(cs) == 1 ? cs : cs[1:n])
            mu = q[gs] .+ 0.5 .* args[5] .+ args[6]
            @test kernel(args...) ≈ sum(normal_cells(mu, s, ys))
            dmu, ds = normal_gradients(mu, s, ys)
            value, (dq, dscale, dc) = ad_value_and_gradient(prepared, args...)
            @test value ≈ sum(normal_cells(mu, s, ys))
            @test dq ≈ [sum(dmu[gs .== k]) for k in 1:groups]
            @test dscale ≈ ds
            @test dc ≈ (length(args[6]) == n ? dmu : [sum(dmu)])
        end
        @test_throws DimensionMismatch kernel(q, s, y[1:5], g, x, c)
    end
    @test occursin("ReactiveKernels._plate_row_read", string(code_expr(prepare(composed_total))))
    # A plain gather has no arrays inside: its reads keep their name, which the
    # generated reverse looks for (`_pr_span_loop`).
    gather = string(code_expr(prepare(gathered_total)))
    @test occursin("ReactiveKernels._plate_read", gather) && !occursin("_plate_row_read", gather)
    # The one loop of a plate over one argument asks nothing about the arrays
    # inside, so it keeps the read that stretches them.
    for kernel in native_forms(composed_one_total, q, s, g, x, c)
        program = string(code_expr(kernel))
        @test !occursin("ReactiveKernels._plate_spans_axis", program)
        @test !occursin("ReactiveKernels._plate_row_read", program)
        for (xs, cs) in cases
            mu = q[g] .+ 0.5 .* xs .+ cs
            @test kernel(q, s, g, xs, cs) ≈ sum(@. -0.5 * (mu / s)^2 - log(s))
        end
    end
end

# A sum without a division, which the generated reverse's vector form takes too.
@kernel composed_product(q::Vector{Float64}, p::Float64, y::Vector{Float64}, g::Vector{Int},
                         x::Vector{Float64}, c::Vector{Float64}) = begin
    mu = q[g] .+ 0.5 .* x .+ c
    total::Float64 = sum(plate(y, mu, p) do yi, m, pi
        pi * (yi - m)^2
    end)
end

@testset "the generated reverse of a composed column with a one-entry array" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    rows, groups, p = 37, 5, 1.3
    g = mod1.(1:rows, groups)
    q = [0.3, -0.2, 0.9, 1.4, -0.6]
    y, x, c = sin.(1:rows), cos.(0.3 .* (1:rows)), 0.01 .* collect(1:rows)
    for setting in (true, :vector), kernel in with_plate_reverse(() -> native_forms(composed_product, q, p, y, g, x, c), setting)
        @test with_plate_reverse(() -> plate_reverse_report(kernel, (1, 2, 6)), setting) == [:total => "rule"]
        prepared = with_plate_reverse(setting) do
            prepare_ad(kernel, backend, q, p, y, g, x, c; active = (:q, :p, :c))
        end
        for (xs, cs) in ((x, c), (x, [0.25]), ([0.4], c), ([0.4], [0.25]))
            d = y .- (q[g] .+ 0.5 .* xs .+ cs)
            value, (dq, dp, dc) = ad_value_and_gradient(prepared, q, p, y, g, xs, cs)
            @test value ≈ p * sum(abs2, d)
            @test dq ≈ [-2p * sum(d[g .== k]) for k in 1:groups]
            @test dp ≈ sum(abs2, d)
            @test dc ≈ (length(cs) == rows ? -2p .* d : [-2p * sum(d)])
        end
    end
end

@testset "the check and the row's read of a composed column" begin
    RK = ReactiveKernels
    lazy, column = Base.broadcasted, RK._cell_array_broadcast
    x, axis = [0.2, 0.8, 1.5], (Base.OneTo(3),)
    wide = lazy(+, (lazy(*, x, k) for k in 1:40)...)
    spanning = (lazy(+, x, 1.0), lazy(+, [3, 1, 2], lazy(*, 0.5, x)), lazy(+, x, fill(10.0)), lazy(+, x, Ref(2)),
                lazy(+, x, column(lazy(*, 2, x))), lazy(muladd, x, (1, 2, 3), view([0.0, 1.0, 2.0, 3.0], 2:4)), wide)
    for bc in spanning
        a = column(bc)
        @test RK._plate_spans_axis(axis, a)
        @test !RK._plate_spans_axis((Base.OneTo(4),), a)
        @test [RK._plate_row_read(a, CartesianIndex(i)) for i in 1:3] == [a[i] for i in 1:3] ≈ copy(Base.Broadcast.instantiate(bc))
        @test @inferred(RK._plate_row_read(a, CartesianIndex(1))) isa eltype(a)
    end
    # One entry for all rows, also where it is the only array of a nested part.
    for bc in (lazy(+, x, [10.0]), lazy(+, x, lazy(*, 2.0, [10.0])), lazy(+, x, column(lazy(*, 2.0, [10.0]))))
        @test !RK._plate_spans_axis(axis, column(bc))
    end
end

# A position from the data is checked, whether the column stays composed (a gather
# in a non-allocating program) or is stored (`prepare`, and a cell that indexes
# it). `--check-bounds=yes` would hide a lost check.
@kernel far_gather(a::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}, g::Vector{Int}) = begin
    mu = a .+ 0.5 .* x
    nu = mu[g]
    total::Float64 = sum(plate(y, nu) do yi, m
        (yi - m)^2
    end)
end
@kernel far_row(a::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}, g::Vector{Int}) = begin
    mu = a .+ 0.5 .* x
    total::Float64 = sum(plate(y, g) do yi, gi
        (yi - mu[gi])^2
    end)
end

@testset "a position from the data outside a composed column throws" begin
    a, x, y = [0.1, 0.2, 0.3], [1.0, 2.0, 3.0], [0.5, -0.5]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    forms = native_forms(far_gather, a, x, y, [1, 3])
    composed = count(k -> occursin("_cell_array_broadcast", string(code_expr(k))), forms)
    @test composed == length(forms) - 1
    for kernel in (forms..., native_forms(far_row, a, x, y, [1, 3])...)
        prepared = prepare_ad(kernel, backend, a, x, y, [1, 3]; active = :a)
        mu = a .+ 0.5 .* x
        value, da = ad_value_and_gradient(prepared, a, x, y, [1, 3])
        @test kernel(a, x, y, [1, 3]) ≈ value ≈ sum(abs2, y .- mu[[1, 3]])
        @test da ≈ [-2 * (y[1] - mu[1]), 0.0, -2 * (y[2] - mu[3])]
        for g in ([1, 4], [0, 1])
            @test_throws BoundsError kernel(a, x, y, g)
            @test_throws BoundsError ad_value_and_gradient(prepared, a, x, y, g)
        end
    end
end

end
