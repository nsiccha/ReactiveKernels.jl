module CellArrayTests
using Test, ReactiveKernels, DifferentiationInterface, Enzyme
import InteractiveUtils

include("prepared_structure.jl")

# Embedding must keep Julia's call boundary even when an argument is a
# projection or another expression used repeatedly by the nested body.
argument_once = ReactiveKernels._embedded_statements(:(function (__constants__, __callables__, x)
    return x + x
end), [:(popfirst!(xs))], :result, 0)
@eval function embedded_argument_once(xs)
    $(argument_once...)
    result
end
@testset "embedded arguments evaluate once" begin
    values = [2.0, 3.0]
    @test embedded_argument_once(values) == 4.0
    @test values == [3.0]
end

@kernel column_squares(x::Matrix{Float64}) = begin
    columns = plate(axes(x, 2)) do j
        cells = plate(axes(x, 1)) do i
            abs2(x[i, j])
        end
        sum(cells)
    end
    total = sum(columns)
    return total
end
@kernel array_columns(x, scale::Float64) = begin
    multiplied = scale .* x
    shifted = multiplied .+ 0
    table = hcat(shifted, x)
    total = column_squares(table)
    return total
end
@kernel event_columns(groups, scale::Float64) = begin
    values = plate(eachindex(groups)) do event
        array_columns(groups[event], scale)
    end
    total = sum(values)
    return total
end
@kernel literal_columns(groups, scale::Float64) = begin
    values = plate(eachindex(groups)) do event
        shifted = @. scale + groups[event]
        table = [groups[event] shifted groups[event]]
        column_squares(table)
    end
    total = sum(values)
    return total
end
@kernel inline_columns(groups, scale::Float64) = begin
    values = plate(eachindex(groups)) do event
        column_squares(Base.hcat(scale .* groups[event], groups[event]))
    end
    total = sum(values)
    return total
end
@kernel affine_columns(groups, scale::Float64) = begin
    values = plate(eachindex(groups)) do event
        shifted = scale .+ (scale - 1) .* groups[event]
        table = hcat(shifted, groups[event])
        column_squares(table)
    end
    total = sum(values)
    return total
end
@kernel paired_broadcasts(x, c, scale::Float64) = begin
    left = x .* scale
    right = c .* scale
    table = hcat(left, right)
    total = column_squares(table)
    return total
end
@kernel promoted_entries(x) = begin
    shifted = x .* 2
    table = hcat(shifted, x)
    value = table[1, 1] + table[1, 2]
    return value
end
@kernel broadcast_matrix(x, y) = begin
    shifted = x .+ y
    table = hcat(shifted, shifted)
    total = column_squares(table)
    return total
end
@kernel composed_runs(q::Vector{Float64}, idx::Vector{Int}, x::Vector{Float64}) = begin
    gathered = ReactiveKernels._readonly_gather(q, idx)
    terms = plate(gathered, x) do a, z
        table = hcat(a, z)
        abs2(table[1, 1] - table[1, 2])
    end
    total = sum(terms)
    return total
end
@kernel eager_error(x) = begin
    transformed = log.(x)
    value = transformed[1]
    return value
end
@kernel incompatible_shapes(x, y) = begin
    table = hcat(x, y)
    total = column_squares(table)
    return total
end
@kernel converted_array(x) = begin
    table::Matrix{Float64} = hcat(x, x)
    total = column_squares(table)
    return total
end
@kernel checked_array_type(x) = begin
    table = hcat(x, x)
    total = column_squares(table)
    return total
end
@kernel checked_fill_type(x, n::Int) = begin
    column = fill(x, n)
    table = hcat(column, column)
    total = column_squares(table)
    return total
end
@kernel checked_fill_matrix(x, m::Int, n::Int) = begin
    table = fill(x, m, n)
    total = column_squares(table)
    return total
end
@kernel checked_array_events(groups) = begin
    values = plate(eachindex(groups)) do i
        table = hcat(groups[i], groups[i])
        column_squares(table)
    end
    total::Float64 = sum(values)
    return total
end
# A user check can observe the concrete storage; only authored formal type
# checks can use a recipe's represented type without materializing it.
dense_strides(table) = (strides(table) == (1, size(table, 1)) ||
    throw(ArgumentError("dense column-major storage required")); nothing)
@kernel storage_checked_columns(table) = begin
    entries = plate(eachindex(table)) do i
        abs2(table[i])
    end
    total = sum(entries)
    return total
end
ReactiveKernels.input_check!(storage_checked_columns, :table, dense_strides, :table)
@kernel storage_checked_array(x) = begin
    table = hcat(x, x)
    total = storage_checked_columns(table)
    return total
end
@kernel partial_broadcast(x, y) = begin
    transformed = x .+ y
    value = transformed[1]
    return value
end
@kernel checked_array_empty_reader(x, y) = begin
    transformed = log.(x)
    table = hcat(transformed, transformed)
    values = plate(y) do v
        table[1, 1] + v
    end
    total::Float64 = sum(values)
    return total
end
@kernel shaped_array_empty_reader(x, y, z) = begin
    table = hcat(x, y)
    values = plate(z) do v
        table[1, 1] + v
    end
    total::Float64 = sum(values)
    return total
end
@kernel earlier_array_error(x) = begin
    transformed = log.(x)
    table = hcat(transformed, transformed)
    values = plate(axes(table, 1)) do i
        a = table[i, 1]
        a >= 0 ? throw(ArgumentError("consumer reached")) : a
    end
    total::Float64 = sum(values)
    return total
end
opaque_sum(x) = sum(x)
@kernel opaque_reader(x) = begin
    table = hcat(x, x)
    value = opaque_sum(table)
    return value
end
@kernel array_index(x, i) = begin
    table = hcat(x, x)
    value = table[i, 2]
    return value
end
@kernel scalar_broadcast(x::Float64) = begin
    shifted::Float64 = x .+ 1.0
    table = hcat(shifted, x)
    value = table[1, 1] + table[1, 2]
    return value
end
struct MutatingReadVector <: AbstractVector{Float64}
    data::Vector{Float64}
    victim::Vector{Float64}
end
Base.size(x::MutatingReadVector) = size(x.data)
function Base.getindex(x::MutatingReadVector, i::Int)
    x.victim[1] = 99.0
    x.data[i]
end
@kernel custom_concat(x, y) = begin
    shifted = x .* 2
    table = hcat(y, shifted)
    value = table[1, 2]
    return value
end
@kernel custom_broadcast(x, y) = begin
    shifted = x .* 2
    values = y .+ shifted
    value = values[1]
    return value
end
function change!(x, dependency)
    x[1] = 99.0
    zero(dependency)
end
@kernel snapshot_before_effect(x) = begin
    table = hcat(x, x)
    rows = size(table, 1)
    @recipe (effectful = true) token = change!(x, rows)
    value = table[1, 1] + token
    return value
end
# A per-row value of a live scalar and a data column, gathered by each group's
# rows in a cell composed into the group plate.
@kernel gathered_rows(rows, y, c::Vector{Float64}, s::Float64) = begin
    scale = exp.(s .+ 0.5 .* c)
    picked = plate(eachindex(rows)) do g
        scale[rows[g]]
    end
    values = plate(picked, y) do p, yg
        terms = plate(p, yg) do v, w
            v * w
        end
        sum(terms)
    end
    total = sum(values)
    return total
end
gathered_rows_data(groups, n) = (rows = [collect(g:groups:n) for g in 1:groups],
    y = [[0.01 * r for r in g:groups:n] for g in 1:groups], c = [0.1 * sin(i) for i in 1:n])

columns_name(spec) = only(name for name in (:event_columns, :inline_columns, :affine_columns, :literal_columns)
    if getglobal(@__MODULE__, name) === spec)
slope_by_difference(k, inputs, h=1e-5) =
    (k(Base.front(inputs)..., last(inputs) + h) - k(Base.front(inputs)..., last(inputs) - h)) / 2h

# When a joined column is chosen at run time, Enzyme can lose track of which array was read
# (benchmark/enzyme_chosen_array_load.jl). We saw EnzymeRuntimeActivityError for the matrix
# data below with Julia 1.10.14 and Enzyme 0.13.239, and with Julia 1.10.12 and Enzyme 0.13.235.
# Only this error at a known call with registered Enzyme counts as a broken check. On the
# development line we require the gradient. Always check a returned gradient against its formula.
function or_refused(gradient, call; known)
    say(what) = known && println("  The gradient of ", call, " ", what, " (Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme),
        isdefined(Enzyme, :require_dogfood_repairs) ? " of the `dogfood` line" : "", ", EnzymeCore ", pkgversion(Enzyme.EnzymeCore), ")")
    result = try
        Some(gradient())
    catch e
        say("stops with an `$(nameof(typeof(e)))`")
        known && !isdefined(Enzyme, :require_dogfood_repairs) && e isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
        return nothing
    end
    say("is given")
    result
end

@testset "array recipes compose through nested scalar readers" begin
    groups = [[0.2, -0.4], Float64[], [0.7, 1.2, -0.1]]
    original = deepcopy(groups)
    for (spec, reference, derivative) in (
        (event_columns, (xs, s) -> sum(x -> sum(abs2, x; init=0.0) * (s^2 + 1), xs; init=0.0),
            (xs, s) -> 2s * sum(x -> sum(abs2, x; init=0.0), xs; init=0.0)),
        (inline_columns, (xs, s) -> sum(x -> sum(abs2, x; init=0.0) * (s^2 + 1), xs; init=0.0),
            (xs, s) -> 2s * sum(x -> sum(abs2, x; init=0.0), xs; init=0.0)),
        (affine_columns, (xs, s) -> sum(x -> sum(v -> abs2(s + (s - 1) * v) + abs2(v), x; init=0.0), xs; init=0.0),
            (xs, s) -> sum(x -> sum(v -> 2(s + (s - 1) * v) * (1 + v), x; init=0.0), xs; init=0.0)),
        (literal_columns, (xs, s) -> sum(x -> 2sum(abs2, x; init=0.0) + sum(v -> abs2(s + v), x; init=0.0), xs; init=0.0),
            (xs, s) -> sum(x -> sum(v -> 2(s + v), x; init=0.0), xs; init=0.0)))
        matrix_groups = [reshape([1.0, 2.0, 3.0, 4.0], 2, 2), zeros(0, 2), ones(1, 3)]
        for data in (groups, [zeros(0)], Vector{Float64}[], [[1.0], [2.0, 3.0]], matrix_groups)
            for (k, bound) in ((prepare(spec), false), (prepare(spec; bound=(; groups=data)), true))
                # Both live and bound data retain the same runtime loop body.
                inputs = bound ? (0.6,) : (data, 0.6)
                @test k(inputs...) ≈ reference(data, 0.6)
                @test derivative(data, 0.6) ≈ slope_by_difference(k, inputs) atol=1e-8 rtol=1e-8
                ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), inputs...; active=:scale)
                gradient = or_refused(() -> ad_gradient(ad, inputs...),
                    "$(columns_name(spec)), $(bound ? "bound" : "live"), $(length(data)) $(eltype(data))";
                    known=data === matrix_groups)
                if gradient === nothing
                    @test_broken false
                else
                    @test something(gradient) ≈ derivative(data, 0.6)
                end
            end
        end
        @test occursin("_cell_array_hcat", string(code_expr(prepare(spec))))
        cache = PreparationCache()
        small = prepare!(cache, spec; bound=(; groups=[ones(2) for _ in 1:3]))
        large = prepare!(cache, spec; bound=(; groups=[ones(5) for _ in 1:60]))
        # Changing both event count and cell width retains runtime loops
        # without growing the emitted body (fresh gensyms may differ).
        shape = prepared_structure(small.ast)
        @test shape == prepared_structure(large.ast)
        @test shape.depth > 0
    end
    @test groups == original
    # Queries still return owned dense authored intermediates.
    x = [0.2, 0.4]
    table = prepare(array_columns; want=:table)(x, 0.6)
    @test table isa Matrix{Float64}
    @test table == hcat(0.6 .* x, x)
    table[1, 2] = 99
    @test x == [0.2, 0.4]
    @test prepare(array_columns; want=:shifted)(x, 0.6) == 0.6 .* x
    @test_throws DomainError prepare(eager_error)([1.0, -1.0])
    @test_throws DimensionMismatch prepare(incompatible_shapes)(ones(2), ones(3))
    @test_throws DimensionMismatch prepare(partial_broadcast)(ones(2), ones(3))
    # A later empty domain cannot suppress an earlier producer's exception
    # or shape validation, including when the empty domain is bound data.
    for bound in (false, true)
        reader = bound ? prepare(checked_array_empty_reader; bound=(; y=Float64[])) :
            prepare(checked_array_empty_reader)
        args(x) = bound ? (x,) : (x, Float64[])
        @test_throws DomainError reader(args([-1.0])...)
        @test reader(args([1.0])...) == 0.0
    end
    shapes = prepare(shaped_array_empty_reader)
    @test_throws DimensionMismatch shapes(ones(2), ones(3), Float64[])
    @test shapes(ones(2), ones(2), Float64[]) == 0.0
    @test_throws DimensionMismatch prepare(shaped_array_empty_reader;
        bound=(; y=ones(3), z=Float64[]))(ones(2))
    @test prepare(shaped_array_empty_reader;
        bound=(; y=ones(2), z=Float64[]))(ones(2)) == 0.0
    # The producer's exception precedes a consumer's competing exception.
    competing = prepare(earlier_array_error)
    err = try competing([1.0, -1.0]); nothing catch e; e end
    @test err isa DomainError && err.val == -1.0
    @test_throws ArgumentError competing([1.0, 1.0])
    @test competing([0.5, 0.25]) ≈ sum(log.([0.5, 0.25]))
    @test prepare(converted_array)(Float32[0.2, 0.4]) ≈ 2sum(abs2, Float64.(Float32[0.2, 0.4]))
    @test prepare(opaque_reader)(x) == 2sum(x)
    @test prepare(array_index)(x, 2) == x[2]
    @test prepare(array_index)(x, 1:2) == x
    @test_throws BoundsError prepare(array_index)(x, 0)
    @test_throws BoundsError prepare(array_index)(x, 3)
    @test prepare(scalar_broadcast)(0.3) == 1.6
    for (spec, expected) in ((custom_concat, 0.4), (custom_broadcast, 0.7))
        source = [0.2, 0.4]
        custom = MutatingReadVector([0.3, 0.5], source)
        @test prepare(spec)(source, custom) ≈ expected
        @test source[1] == 99.0
    end
    @test_throws ReactiveKernels.PlanningError prepare(snapshot_before_effect)
    paired = prepare(paired_broadcasts; bound=(; c=[0.3, 0.7]))
    ad = prepare_ad(paired, AutoEnzyme(; mode=Enzyme.Reverse), x, 0.6; active=:x)
    @test ad_gradient(ad, x, 0.6) ≈ 2 * 0.6^2 .* x
    single = prepare(promoted_entries)
    x32 = Float32[0.2, 0.4]
    @test single(x32) === 3x32[1]
    ad32 = prepare_ad(single, AutoEnzyme(; mode=Enzyme.Reverse), x32; active=:x)
    @test ad_gradient(ad32, x32) == Float32[3, 0]
    column, row = reshape([0.2, 0.4], 2, 1), reshape([0.3, 0.7, -0.2], 1, 3)
    broadcasted = prepare(broadcast_matrix; bound=(; y=row))
    @test broadcasted(column) ≈ 2sum(abs2, column .+ row)
    ad_matrix = prepare_ad(broadcasted, AutoEnzyme(; mode=Enzyme.Reverse), column; active=:x)
    @test ad_gradient(ad_matrix, column) ≈ 4sum(column .+ row; dims=2)
end

# A computed array passed to a typed kernel, from a kernel that is itself
# called by another kernel: one splice deeper than `array_columns` is in
# `event_columns`. The typed formal's check belongs to the call however deep
# it is spliced, in a plate cell or not.
@kernel checked_scaled_table(x, scale) = begin
    scaled = scale .* x
    table = hcat(scaled, scaled)
    total = column_squares(table)
    return total
end
@kernel checked_scaled_events(groups, scale) = begin
    values = plate(eachindex(groups)) do event
        checked_scaled_table(groups[event], scale)
    end
    total::Float64 = sum(values)
    return total
end
@kernel checked_scaled_call(x, scale) = begin
    total = checked_scaled_table(x, scale)
    return total
end
@testset "a typed kernel reached through another kernel keeps its argument check" begin
    reference(xs, s) = sum(x -> 2sum(v -> abs2(s * v), x; init=0.0), xs; init=0.0)
    derivative(xs, s) = sum(x -> 4s * sum(v -> abs2(1.0 * v), x; init=0.0), xs; init=0.0)
    events(bound, groups, s) = bound ?
        prepare(checked_scaled_events; bound=(; groups))(s) :
        prepare(checked_scaled_events)(groups, s)
    rejection(f) = try f(); nothing catch e; e end
    for bound in (false, true)
        # Each active cell refuses its Float32 table as the direct call does,
        # an empty table included.
        for x in (Float32[], Float32[0.2], Float32[0.2, -0.4])
            expected = rejection(() -> prepare(column_squares)(hcat(0.6f0 .* x, 0.6f0 .* x)))
            @test expected isa MethodError
            for err in (rejection(() -> events(bound, [x], 0.6f0)),
                        rejection(() -> prepare(checked_scaled_call)(x, 0.6f0)))
                @test err isa MethodError
                @test err.f == expected.f && err.args == expected.args
            end
        end
        # An empty outer plate evaluates no cell, and so no check.
        @test events(bound, Vector{Float32}[], 0.6f0) == 0.0
        # Accepted tables (a Float64 scale promotes a Float32 cell) give native
        # Julia's values and ordinary reverse derivatives.
        for data in ([[0.2, -0.4], Float64[], [0.7]], Vector{Float64}[], [Float32[0.2, 0.4]])
            k = bound ? prepare(checked_scaled_events; bound=(; groups=data)) :
                prepare(checked_scaled_events)
            inputs = bound ? (0.6,) : (data, 0.6)
            @test k(inputs...) ≈ reference(data, 0.6)
            ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), inputs...; active=:scale)
            @test ad_gradient(ad, inputs...) ≈ derivative(data, 0.6)
        end
    end
    @test prepare(checked_scaled_call)([0.2, -0.4], 0.6) ≈ reference([[0.2, -0.4]], 0.6)
    # More and wider events keep the event loop and grow no emitted body.
    cache = PreparationCache()
    small = prepare!(cache, checked_scaled_events; bound=(; groups=[ones(2) for _ in 1:3]))
    large = prepare!(cache, checked_scaled_events; bound=(; groups=[ones(5) for _ in 1:60]))
    shape = prepared_structure(small.ast)
    @test shape == prepared_structure(large.ast)
    @test shape.depth > 0
end

@testset "composed arrays retain their authored argument types" begin
    checked = prepare(checked_array_type)
    filled = prepare(checked_fill_type)
    for x in ([0.2, 0.4], Float64[])
        @test checked(x) ≈ 2sum(abs2, x; init=0.0)
        @test prepare(storage_checked_array)(x) ≈ 2sum(abs2, x; init=0.0)
        @test filled(0.6, length(x)) ≈ 2length(x) * 0.6^2
    end
    for x in (Float32[0.2, 0.4], Float32[])
        table = hcat(x, x)
        reference = try prepare(column_squares)(table); nothing catch e; e end
        err = try checked(x); nothing catch e; e end
        @test reference isa MethodError && err isa MethodError
        @test err.f == reference.f
        @test only(err.args) isa Matrix{Float32}
        @test err.args == reference.args
        fillerr = try filled(0.6f0, length(x)); nothing catch e; e end
        @test fillerr isa MethodError && fillerr.f == reference.f
        @test only(fillerr.args) == fill(0.6f0, length(x), 2)
    end
    # Even shapes delegated to Base keep its result or its original error.
    # The huge shape has no entries, so this never requests a large buffer.
    matrix = prepare(checked_fill_matrix)
    reference = prepare(column_squares)
    for dims in ((2, 0), (-1, 0), (typemax(Int), 0))
        expected = try reference(fill(0.6, dims)) catch err; err end
        actual = try matrix(0.6, dims...) catch err; err end
        if expected isa Exception
            @test typeof(actual) === typeof(expected)
            @test sprint(showerror, actual) == sprint(showerror, expected)
        else
            @test actual == expected
        end
    end
    # A rejected argument inside an empty outer plate is never evaluated.
    empty_groups = Vector{Float32}[]
    @test prepare(checked_array_events)(empty_groups) == 0.0
    @test prepare(checked_array_events; bound=(;groups=empty_groups))() == 0.0
    @test_throws MethodError prepare(checked_array_events)([Float32[]])
    # Querying an intermediate still returns its authored, owned dense array.
    x = Float32[0.2, 0.4]
    table = prepare(checked_array_type; want=:table)(x)
    @test table isa Matrix{Float32} && table == hcat(x, x)
    table[1, 1] = 9
    @test x == Float32[0.2, 0.4]
end

function event_allocations(groups, spec=event_columns, slope=1.2 * sum(x -> sum(abs2, x), groups); known=false)
    k = prepare(spec; bound=(; groups))
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), 0.6; active=:scale)
    k(0.6)
    @test slope ≈ slope_by_difference(k, (0.6,)) atol=1e-8 rtol=1e-8
    gradient = or_refused(() -> ad_gradient(ad, 0.6),
        "$(columns_name(spec)), counting allocations, $(length(groups)) $(eltype(groups))"; known)
    gradient === nothing && return nothing
    @test something(gradient) ≈ slope
    ((@allocations k(0.6)), (@allocations ad_gradient(ad, 0.6)))
end
@testset "event-dependent recipes allocate independently of event count" begin
    vectors = map(n -> event_allocations([fill(0.1i, 3) for i in 1:n]), (3, 60))
    @test vectors[1] == vectors[2]
    # The scalar subtraction is lifted out of the event loop. Its generated
    # input name must still resolve when composing the remaining broadcast.
    affine = map(n -> event_allocations([fill(0.1i, 3) for i in 1:n], affine_columns,
        sum(i -> 3 * 2 * (0.6 - 0.4 * 0.1i) * (1 + 0.1i), 1:n)), (3, 60))
    @test affine[1] == affine[2]
    # Matrix broadcasts still materialize per event (`_cell_array_broadcast`).
    matrices = map((3, 60)) do n
        counted = nothing
        @testset "$n matrices" begin
            # Both sizes stopped with Julia 1.10.12 and Enzyme 0.13.235.
            counted = event_allocations([fill(0.1i, 2, 2) for i in 1:n]; known=n in (3, 60))
            counted === nothing && @test_broken false
        end
        counted
    end
    any(isnothing, matrices) || @test_broken matrices[1] == matrices[2]
end

@testset "cell composition preserves index-run grouping" begin
    q = [0.2, -0.4, 0.7]
    for (idx, grouped) in (([1, 3, 2], false),
            (repeat([1, 3, 2]; inner=16), true),
            ([fill(2, 32); fill(1, 64)], true))
        x = [0.1sin(i) for i in eachindex(idx)]
        k = prepare(composed_runs; bound=(; idx, x))
        code = string(code_expr(k))
        @test occursin("run_partial", code) == grouped
        @test occursin("_cell_array_hcat", code)
        @test k(q) ≈ sum(abs2, q[idx] .- x)
        gradient = zero(q)
        for i in eachindex(idx)
            gradient[idx[i]] += 2 * (q[idx[i]] - x[i])
        end
        ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), q; active=:q)
        @test ad_gradient(ad, q) ≈ gradient
    end
end

@testset "composed arrays read nonscalar indices entry by entry" begin
    x = [0.2, -0.4, 0.7, 1.1]
    dense = 2.0 .* x
    composed = ReactiveKernels._cell_array_broadcast(Base.broadcasted(*, 2.0, x))
    @test composed isa ReactiveKernels._CellBroadcast
    for I in ([3, 1, 3], 2:3, :, Bool[1, 0, 1, 1], Int[], [CartesianIndex(2)],
              reshape([4, 1], 1, 2))
        @test composed[I] == dense[I]
        @test typeof(composed[I]) == typeof(dense[I])
    end
    @test composed[Int32(2)] === dense[2]
    @test_throws BoundsError composed[[1, 5]]
    table = ReactiveKernels._cell_array_hcat(x, composed)
    full = hcat(x, dense)
    for I in ((:, 2), ([4, 2], 1), (2, :), ([1, 3], [2, 1]), (3,), ([5, 8],), (2, 1, 1))
        @test table[I...] == full[I...]
    end
    @test_throws BoundsError table[[1, 5], 1]
    # Base handles mixed Cartesian indices, including the trailing index in
    # _mapreducedim! that used to invalidate the lowering (test_image_lowering.jl).
    for I in ((2, CartesianIndex()), (CartesianIndex(2), 1), (:, CartesianIndex(2)),
              (CartesianIndex(3, 2), CartesianIndex()))
        @test table[I...] == full[I...]
    end
    @test composed[2, CartesianIndex()] === dense[2]
    @test_throws BoundsError table[5, CartesianIndex(1)]
    @test which(getindex, Tuple{ReactiveKernels._CellArray,Int,CartesianIndex{0}}).module === Base
end

@testset "a composed value gathered by each group's rows computes those rows" begin
    for groups in (3, 40)
        d = gathered_rows_data(groups, 400)
        reference(s) = sum(sum(exp.(s .+ 0.5 .* d.c[r]) .* yg)
                           for (r, yg) in zip(d.rows, d.y))
        for (k, inputs) in ((prepare(gathered_rows), (d.rows, d.y, d.c, 0.3)),
                            (prepare(gathered_rows; bound=d), (0.3,)))
            @test occursin("_cell_array_broadcast", string(code_expr(k)))
            @test k(inputs...) ≈ reference(0.3)
            # The derivative in `s` of a sum of `exp(s + ...)` terms is the sum.
            ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), inputs...; active=:s)
            @test ad_gradient(ad, inputs...) ≈ reference(0.3)
        end
    end
    # Each row is computed once per call. Before, every group computed the
    # whole per-row value (40 groups: 40 vectors of 1200 entries).
    bytes = map((3, 40)) do groups
        k = prepare(gathered_rows; bound=gathered_rows_data(groups, 1200))
        k(0.3)
        @allocated k(0.3)
    end
    # Since 0.2.69 neither call allocates, and 0 bytes for 40 groups is the
    # best case.
    @test bytes[2] == 0 || bytes[2] < 2bytes[1]
end

# A gather of a computed vector reads what `view` reads and has its type, without
# `view`'s per-call alias check: nothing writes either side of a read-only gather.
@testset "read-only gather of a Vector" begin
    source = [10.0, 20.0, 30.0, 40.0]
    rows = [4, 1, 1]
    gathered = ReactiveKernels._readonly_gather(source, rows)
    @test typeof(gathered) === typeof(view(source, rows))
    @test gathered == [40.0, 10.0, 10.0]
    @test parent(gathered) === source
    @test parentindices(gathered)[1] === rows
    @test isempty(ReactiveKernels._readonly_gather(source, Int[]))
    @test_throws BoundsError ReactiveKernels._readonly_gather(source, [1, 5])
    @test_throws BoundsError ReactiveKernels._readonly_gather(source, [0])
    # Indices that are the parent's own storage still read the right entries.
    self = [2, 1, 3]
    @test ReactiveKernels._readonly_gather(self, self) == [1, 2, 3]
    # Everything else keeps Base's view: a boolean mask and a range index.
    @test ReactiveKernels._readonly_gather(source, [true, false, true, false]) == [10.0, 30.0]
    @test ReactiveKernels._readonly_gather(source, 2:3) == [20.0, 30.0]
    # Narrower bit integers and contiguous 1-D SubArray parents share the zero-copy path.
    rows32 = Int32[4, 1, 1]
    @test ReactiveKernels._readonly_gather(source, rows32) == [40.0, 10.0, 10.0]
    for sub in (view(source, 1:4), view(source, Base.OneTo(4)), view(reshape(source, 4, 1), :, 1))
        @test ReactiveKernels._readonly_gather(sub, rows) == [40.0, 10.0, 10.0]
        @test ReactiveKernels._readonly_gather(sub, rows32) == [40.0, 10.0, 10.0]
        @test (@allocated ReactiveKernels._readonly_gather(sub, rows)) == 0
        @test (@allocated ReactiveKernels._readonly_gather(sub, rows32)) == 0
        @test_throws BoundsError ReactiveKernels._readonly_gather(sub, [1, 5])
    end
end

# A broadcast that a nested plate reads as one of its lanes composes into that
# plate's cells: each cell evaluates its own entry, so a group stores no array.
@kernel lane_series(b::Vector{Vector{Float64}}, y::Vector{Vector{Float64}},
                    off::Vector{Float64}, s::Float64) = begin
    values = plate(eachindex(y)) do g
        m = off[g] .+ s .* b[g]
        terms = plate(m, y[g]) do mi, yi
            abs2(yi - mi)
        end
        sum(terms)
    end
    total = sum(values)
    return total
end
# A function that can throw keeps its eager materialization: its error comes
# before the plate, also when that plate reads no entry.
@kernel lane_eager(b::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}) = begin
    values = plate(eachindex(y)) do g
        m = log.(b[g])
        terms = plate(m, y[g]) do mi, yi
            yi * mi
        end
        sum(terms)
    end
    total = sum(values)
    return total
end
# A reader that is not a plate lane keeps the value stored.
@kernel lane_escapes(b::Vector{Vector{Float64}}, y::Vector{Vector{Float64}}, s::Float64) = begin
    values = plate(eachindex(y)) do g
        m = s .* b[g]
        terms = plate(m, y[g]) do mi, yi
            yi * mi
        end
        sum(terms) + opaque_sum(m)
    end
    total = sum(values)
    return total
end
lane_series_value(b, y, off, s) =
    sum((sum(abs2, y[g] .- (off[g] .+ s .* b[g]); init=0.0) for g in eachindex(y)); init=0.0)
lane_series_off(b, y, off, s) = [-2sum(y[g] .- (off[g] .+ s .* b[g]); init=0.0) for g in eachindex(y)]
lane_series_s(b, y, off, s) =
    sum((-2sum(b[g] .* (y[g] .- (off[g] .+ s .* b[g])); init=0.0) for g in eachindex(y)); init=0.0)
function lane_series_bytes(width)
    b = [fill(0.1g, width) for g in 1:3]; y = [fill(0.2, width) for _ in 1:3]
    off = fill(0.3, 3)
    k = prepare(lane_series)
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), b, y, off, 0.7; active=:off)
    k(b, y, off, 0.7), ad_gradient(ad, b, y, off, 0.7)
    ((@allocated k(b, y, off, 0.7)), (@allocated ad_gradient(ad, b, y, off, 0.7)))
end

@testset "a broadcast read as a nested plate's lane composes into its cells" begin
    k = prepare(lane_series)
    @test occursin("_cell_array_broadcast", string(code_expr(k)))
    s = 0.7
    for (b, y) in (([[0.2, -0.4, 0.9], [0.5], Float64[]], [[0.1, 0.3, -0.2], [1.5], Float64[]]),
                   # A one-entry lane is extended over the other lane, as broadcasting does.
                   ([[0.4], [0.2, 0.6]], [[0.1, 0.3, -0.2], [0.5, 0.25]]),
                   (Vector{Float64}[], Vector{Float64}[]))
        off = collect(0.1 .* eachindex(y))
        @test k(b, y, off, s) ≈ lane_series_value(b, y, off, s)
        ad_off = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), b, y, off, s; active=:off)
        @test ad_gradient(ad_off, b, y, off, s) ≈ lane_series_off(b, y, off, s)
        ad_s = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), b, y, off, s; active=:s)
        @test ad_gradient(ad_s, b, y, off, s) ≈ lane_series_s(b, y, off, s)
    end
    # Unequal lanes still fail as broadcasting them fails.
    @test_throws DimensionMismatch k([[0.2, 0.4]], [[0.1, 0.2, 0.3]], [0.0], s)
    # No array is stored per group: neither the value nor its gradient
    # allocates more for wider groups.
    @test lane_series_bytes(4) == lane_series_bytes(64)
    # A function that can throw is materialized at its own statement, so its
    # error comes first (`_cell_array_broadcast` admits total functions only).
    eager = prepare(lane_eager)
    @test eager([[1.0, 2.0]], [[0.5, 0.25]]) ≈ 0.25log(2.0)
    @test_throws DomainError eager([[1.0], [-1.0]], [[0.5], Float64[]])
    # A value that another reader receives whole stays stored.
    escapes = prepare(lane_escapes)
    @test !occursin("_cell_array_broadcast", string(code_expr(escapes)))
    @test escapes([[0.2, 0.4]], [[0.5, 0.25]], 0.5) ≈ (0.5 * 0.1 + 0.25 * 0.2) + (0.1 + 0.2)
end

# On Julia 1.14 a nested plate asks for the element type of its lanes with
# `_plate_element_type`. A pass that takes it for a reader of the entries stores the lane.
@testset "the element type of a lane is no read of its entries" begin
    for query in (GlobalRef(Base, :eltype), GlobalRef(ReactiveKernels, :_plate_element_type))
        ex = Expr(:call, query, :lane)
        @test ReactiveKernels._cell_array_reads(ex, Set([:lane]))
        @test ReactiveKernels._nonalloc_entry_reads(ex, Set([:lane])) == 0
    end
    @test !ReactiveKernels._cell_array_reads(:(opaque_sum(lane)), Set([:lane]))
    @test ReactiveKernels._nonalloc_entry_reads(:(opaque_sum(lane)), Set([:lane])) == 1
end

# A composed broadcast of 32 or more operands, one n-ary `.+` of many terms
# (snag plate-cell-n-ary-3391765b). Base's tuple `map`, `instantiate`, element
# typing and entry read stop specializing there; the cell keeps a concrete,
# type-stable program at every width, so ordinary Reverse differentiates it.
macro wide_lane(name, width)
    terms = [:(q[$i] .* xs[$i][g]) for i in 1:width]
    m = Expr(:call, :.+, :(off[g]), terms...)
    esc(:(@kernel $name(xs::Vector{Vector{Vector{Float64}}}, y::Vector{Vector{Float64}},
                        off::Vector{Float64}, q::Vector{Float64}) = begin
        values = plate(eachindex(y)) do g
            m = $m
            terms = plate(m, y[g]) do mi, yi
                abs2(yi - mi)
            end
            sum(terms)
        end
        total = sum(values)
        return total
    end))
end
@wide_lane wide_lane31 31
@wide_lane wide_lane32 32
@wide_lane wide_lane40 40
wide_lane_mean(xs, off, q, g) = off[g] .+ sum(q[k] .* xs[k][g] for k in eachindex(q))
wide_lane_value(xs, y, off, q) = sum((sum(abs2, y[g] .- wide_lane_mean(xs, off, q, g); init=0.0)
                                      for g in eachindex(y)); init=0.0)
wide_lane_q(xs, y, off, q) = [sum((-2sum(xs[k][g] .* (y[g] .- wide_lane_mean(xs, off, q, g)); init=0.0)
                                   for g in eachindex(y)); init=0.0) for k in eachindex(q)]

@testset "a composed broadcast of 32 or more operands stays type stable" begin
    lens = [3, 1, 0, 5]
    for (width, spec) in ((31, wide_lane31), (32, wide_lane32), (40, wide_lane40))
        xs = [[[0.01k * g + 0.1j for j in 1:lens[g]] for g in eachindex(lens)] for k in 1:width]
        y = [[0.2j - 0.1g for j in 1:lens[g]] for g in eachindex(lens)]
        off = collect(0.1 .* eachindex(lens))
        q = 0.05 .* sin.(1:width)
        k = prepare(spec; type_stability=:error)
        @test occursin("_cell_array_broadcast", string(code_expr(k)))
        @test k(xs, y, off, q) ≈ wide_lane_value(xs, y, off, q)
        ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), xs, y, off, q;
                        active=:q, type_stability=:error)
        @test ad_gradient(ad, xs, y, off, q) ≈ wide_lane_q(xs, y, off, q)
    end
    # Unequal operands still fail as broadcasting them fails.
    xs = [i == 40 ? [[0.1, 0.2, 0.3]] : [[0.1, 0.2]] for i in 1:40]
    @test_throws DimensionMismatch prepare(wide_lane40)(
        xs, [[0.1, 0.2]], [0.0], fill(0.1, 40))
end

# A group's gather of a computed vector, read only through a broadcast that a
# nested plate reads as its lane, borrows the vector instead of copying it.
@kernel lane_gather(w::Vector{Vector{Float64}}, traj::Vector{Int}, rows,
                    y::Vector{Vector{Float64}}, k::Float64, off::Vector{Float64}) = begin
    wv = plate(w) do wt
        exp(k) .* wt
    end
    values = plate(eachindex(y)) do g
        c = wv[traj[g]][rows[g]]
        m = off[g] .+ c
        terms = plate(m, y[g]) do mi, yi
            abs2(yi - mi)
        end
        sum(terms)
    end
    total = sum(values)
    return total
end
# The same gather, also returned whole from each cell, keeps its copy.
@kernel lane_gather_escapes(w::Vector{Vector{Float64}}, traj::Vector{Int},
                            rows::Vector{Vector{Int}}, k::Float64) = begin
    wv = plate(w) do wt
        exp(k) .* wt
    end
    picked = plate(eachindex(rows)) do g
        wv[traj[g]][rows[g]]
    end
    return picked
end
lane_gather_value(w, traj, rows, y, k, off) = sum((sum(abs2,
    y[g] .- (off[g] .+ exp(k) .* w[traj[g]][rows[g]]); init=0.0) for g in eachindex(y)); init=0.0)
lane_gather_k(w, traj, rows, y, k, off) = sum((-2sum(exp(k) .* w[traj[g]][rows[g]] .*
    (y[g] .- (off[g] .+ exp(k) .* w[traj[g]][rows[g]])); init=0.0) for g in eachindex(y)); init=0.0)
function lane_gather_bytes(width)
    w = [collect(range(0.1, 1.0; length=80)), collect(range(-0.5, 0.4; length=80))]
    traj = [1, 2, 1]; rows = [collect(1:width), collect(2:width+1), collect(3:width+2)]
    y = [fill(0.2, width) for _ in 1:3]; off = [0.1, -0.2, 0.3]
    k = prepare(lane_gather)
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), w, traj, rows, y, 0.3, off; active=:k)
    k(w, traj, rows, y, 0.3, off), ad_gradient(ad, w, traj, rows, y, 0.3, off)
    ((@allocated k(w, traj, rows, y, 0.3, off)), (@allocated ad_gradient(ad, w, traj, rows, y, 0.3, off)))
end

@testset "a gather read only entry by entry borrows its source" begin
    k = prepare(lane_gather)
    @test occursin("_cell_array_gather", string(code_expr(k)))
    w = [collect(0.1:0.1:1.0), collect(-0.5:0.1:0.4)]
    traj = [1, 2, 1]; off = [0.1, -0.2, 0.3]
    for (rows, y) in (([[1, 3, 3, 7], [10, 2], Int[]], [[0.1, 0.4, -0.3, 0.2], [0.5, -0.1], Float64[]]),
                      # A range index borrows as an integer vector does; the values agree.
                      ([2:4, 1:2, 5:5], [[0.1, 0.4, -0.3], [0.5, -0.1], [0.2]]))
        @test k(w, traj, rows, y, 0.3, off) ≈ lane_gather_value(w, traj, rows, y, 0.3, off)
        ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), w, traj, rows, y, 0.3, off; active=:k)
        @test ad_gradient(ad, w, traj, rows, y, 0.3, off) ≈ lane_gather_k(w, traj, rows, y, 0.3, off)
    end
    # Every index is checked at the gather, as Julia's indexing checks it.
    @test_throws BoundsError k(w, traj, [[1, 11], [1], Int[]],
        [[0.1, 0.2], [0.3], Float64[]], 0.3, off)
    # Neither the value nor its gradient allocates more for wider groups.
    @test lane_gather_bytes(4) == lane_gather_bytes(64)
    # A gather returned whole is an owned copy, as authored.
    escapes = prepare(lane_gather_escapes)
    @test !occursin("_cell_array_gather", string(code_expr(escapes)))
    picked = escapes(w, traj, [[1, 2], [3], Int[]], 0.0)
    @test picked == [w[1][[1, 2]], w[2][[3]], Float64[]]
    @test all(p -> p isa Vector{Float64}, picked)
end

# A typed array literal `T[a, b, ...]` parses as an index into `T`
# (`Expr(:ref, T, a, b, ...)`), but it builds a vector and gathers nothing:
# read entry by entry it keeps Julia's literal. Routed through the gather's
# generic method it would splat its entries, and past Julia's 32-element
# splat limit that call dispatches at run time (snag `prepare-the-char-bd53b0dc`:
# an RKPPL elementwise prior argument `Float64[s1, ..., s40]`).
for n in (4, 32, 40)
    entries = [:(a * $(Float64(j)) + b) for j in 1:n]
    @eval @kernel $(Symbol(:typed_literal_scales_, n))(a::Float64, b::Float64,
                                                      x::Vector{Float64}) = begin
        s = Float64[$(entries...)]
        terms = plate(x, s) do xi, si
            abs2(xi / si)
        end
        total = sum(terms)
        return total
    end
end
typed_literal_value(a, b, x) = sum(abs2(x[j] / (a * j + b)) for j in eachindex(x))
typed_literal_a(a, b, x) = sum(-2abs2(x[j]) * j / (a * j + b)^3 for j in eachindex(x))

@testset "a typed array literal read entry by entry is not a gather" begin
    for (n, spec) in ((4, typed_literal_scales_4), (32, typed_literal_scales_32),
                      (40, typed_literal_scales_40))
        k = prepare(spec; type_stability=:error)
        @test !occursin("_cell_array_gather", string(code_expr(k)))
        x = collect(range(0.1, 2.0; length=n))
        @test k(0.3, 1.1, x) ≈ typed_literal_value(0.3, 1.1, x)
        ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), 0.3, 1.1, x;
                        active=:a, type_stability=:error)
        @test ad_gradient(ad, 0.3, 1.1, x) ≈ typed_literal_a(0.3, 1.1, x)
    end
end

# A gather also passed to a declared argument stays borrowed: the check reads
# its view as the copy Julia's indexing returns (`_CellGathered`), the
# `Vector{Float64}` that `gather_squares` declares. A view the source's own
# indexing returns, which has the type a borrowed column has, and an authored
# `view` are refused as Julia refuses the call.
@kernel gather_squares(v::Vector{Float64}) = begin
    terms = plate(v) do vi
        abs2(vi)
    end
    total = sum(terms)
    return total
end
@kernel checked_gather(x, idx, y::Vector{Vector{Float64}}, k::Float64) = begin
    values = plate(eachindex(y)) do g
        c = x[idx[g]]
        m = k .+ c
        terms = plate(m, y[g]) do mi, yi
            abs2(yi - mi)
        end
        sum(terms) + gather_squares(c)
    end
    total = sum(values)
    return total
end
@kernel checked_view(x, idx, y::Vector{Vector{Float64}}, k::Float64) = begin
    values = plate(eachindex(y)) do g
        c = view(x, idx[g])
        m = k .+ c
        terms = plate(m, y[g]) do mi, yi
            abs2(yi - mi)
        end
        sum(terms) + gather_squares(c)
    end
    total = sum(values)
    return total
end
checked_gather_value(x, idx, y, k) = sum((sum(abs2, y[g] .- (k .+ x[idx[g]]); init=0.0) +
    sum(abs2, x[idx[g]]; init=0.0) for g in eachindex(y)); init=0.0)
checked_gather_k(x, idx, y, k) =
    sum((-2sum(y[g] .- (k .+ x[idx[g]]); init=0.0) for g in eachindex(y)); init=0.0)
function checked_gather_bytes(width)
    x = collect(range(0.1, 2.0; length=80))
    idx = [collect(1:width), collect(2:width+1), collect(3:width+2)]
    y = [fill(0.2, width) for _ in 1:3]
    k = prepare(checked_gather)
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), x, idx, y, 0.3; active=:k)
    k(x, idx, y, 0.3), ad_gradient(ad, x, idx, y, 0.3)
    ((@allocated k(x, idx, y, 0.3)), (@allocated ad_gradient(ad, x, idx, y, 0.3)))
end

@testset "a gather passed to a declared argument stays borrowed" begin
    k = prepare(checked_gather)
    @test occursin("_cell_array_gathered", string(code_expr(k)))
    x = collect(range(0.1, 2.0; length=80))
    idx = [[1, 3, 3, 7], [10, 2]]
    y = [[0.1, 0.4, -0.3, 0.2], [0.5, -0.1]]
    @test k(x, idx, y, 0.3) ≈ checked_gather_value(x, idx, y, 0.3)
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), x, idx, y, 0.3; active=:k)
    @test ad_gradient(ad, x, idx, y, 0.3) ≈ checked_gather_k(x, idx, y, 0.3)
    # Neither the value nor its gradient copies the gather per group.
    @test checked_gather_bytes(4) == checked_gather_bytes(64)
    check = ReactiveKernels._AuthoredInputCheck{Vector{Float64},:v}()
    B = reshape(collect(1.0:12.0), 3, 4)
    columns = collect(eachcol(B))
    err = try k(columns, [1, 2], [fill(0.1, 3), fill(0.2, 3)], 0.3); nothing catch e; e end
    @test err isa MethodError && err.f === check && only(err.args) === columns[1]
    err = try prepare(checked_view)(x, idx, y, 0.3); nothing catch e; e end
    @test err isa MethodError && err.f === check && only(err.args) isa SubArray &&
        only(err.args) == x[idx[1]]
    # The checked representation is the authored value's type and contents.
    v = collect(1.0:5.0)
    for (source, I) in ((v, ([1, 3, 3],)), (v, (2:4,)), (v, (:,)), (B, ([3, 1], 2)),
                        (B, (:, 2)), (B, (1:2, [4, 1])), (columns, (2,)))
        gathered = ReactiveKernels._cell_array_gathered(
            ReactiveKernels._cell_array_gather(source, I...), typeof(source))
        authored = source[I...]
        @test ReactiveKernels._cell_array_authored_type(typeof(gathered)) === typeof(authored)
        value = ReactiveKernels._cell_array_materialize(gathered)
        @test typeof(value) === typeof(authored) && value == authored
    end
end

# A cell's dotted value read by an inner branch plate whose condition is its
# first recipe. That plate asks whether its first-cell reads of the prepared
# lanes can throw (`_plate_condition_at_entry_movable`, a type-only query), so
# the cell's broadcast still composes into the lanes the inner plate reads
# instead of filling a vector in every cell (RKPPL test_cell_broadcast_arrays,
# "a cell branch its operand types decide costs what its arm costs").
@kernel branch_reads_cell_value(x::Vector{Vector{Float64}}, y::Vector{Vector{Float64}},
                                b::Float64, k::Float64, s::Float64) = begin
    totals = plate(x, y) do xi, yi
        m = b .+ xi .* k
        inner = plate(yi, m) do yj, mj
            if s > 0
                -(yj - mj)^2 / s
            else
                -Inf
            end
        end
        cell_total::Float64 = sum(inner)
        cell_total
    end
    total::Float64 = sum(totals)
    return total
end
branch_cell_data(n) = ([collect(range(0.5, 2.0; length=5)) .+ 0.01c for c in 1:n],
                       [fill(0.4, 5) .+ 0.001c for c in 1:n])
function branch_cell_bytes(n)
    x, y = branch_cell_data(n)
    k = prepare(branch_reads_cell_value)
    k(x, y, -0.2, 1.1, 1.3)
    @allocated k(x, y, -0.2, 1.1, 1.3)
end

@testset "a cell value an inner branch plate reads entry by entry composes" begin
    x, y = branch_cell_data(13)
    k = prepare(branch_reads_cell_value)
    @test k(x, y, -0.2, 1.1, 1.3) ≈
        sum(sum(@. -(y[c] - (-0.2 + x[c] * 1.1))^2 / 1.3) for c in 1:13)
    @test k(x, y, -0.2, 1.1, -1.0) == -Inf
    branch_cell_bytes(4)
    @test branch_cell_bytes(4) == branch_cell_bytes(64)
end

# A plate runs a cell's shared work once above its loop, behind a guard that
# holds the first cell's own work as a program (`_plate_hoist_guard`). That
# program reads an array of the body as the loop does, so it does not keep the
# array from composing: a gather still borrows its source, and a cell's matrix
# allocates nothing.
@kernel guarded_gather(alpha::Vector{Float64}, idx::Vector{Int}, x::Vector{Float64},
                       y::Vector{Float64}, b::Float64, s::Float64) = begin
    r = alpha[idx]
    rows = plate(r, x, y) do ri, xi, yi
        location = ri + b * xi
        shared = log(s)
        -shared - abs2(yi - location)
    end
    total = sum(rows)
    return total
end
# With `count == 0` the first branch's `weighted` is a constant the plate runs
# ahead of its cells, past the read of `eta`.
@kernel guarded_columns(y::Vector{Float64}, eta::Matrix{Float64}, count::Int) = begin
    nrows = size(eta, 1)
    columns = plate(axes(eta, 2)) do k
        cells = plate(1:nrows) do i
            entry = eta[i, k]
            value = if nrows == 1
                weighted = count == 0 ? 0.0 : count * log1p(abs2(entry))
                other = count == 1 ? 0.0 : entry
                weighted + other
            else
                -abs2(y[i] - entry)
            end
            value
        end
        sum(cells)
    end
    total = sum(columns)
    return total
end
@kernel guarded_cell_matrix(x::Vector{Vector{Float64}}, y::Vector{Vector{Float64}},
                            b::Float64, count::Int) = begin
    totals = plate(x, y) do xi, yi
        eta = b .+ xi
        table = hcat(eta, xi)
        guarded_columns(yi, table, count)
    end
    total = sum(totals)
    return total
end
function guarded_gather_bytes(k, n)
    alpha, idx, x, y = collect(0.1:0.1:0.6), [mod1(5i, 6) for i in 1:n], fill(0.3, n), fill(0.2, n)
    k(alpha, idx, x, y, 0.4, 1.3)
    @allocated k(alpha, idx, x, y, 0.4, 1.3)
end
function guarded_matrix_bytes(k, n)
    x, y = [fill(0.1c, 5) for c in 1:n], [fill(0.2, 5) for _ in 1:n]
    k(x, y, 0.4, 0)
    @allocated k(x, y, 0.4, 0)
end

@testset "work a guard holds as a program composes like the loop's" begin
    calls(k, name) = occursin(string(name), string(code_expr(k)))
    alpha, idx = collect(0.1:0.1:0.6), [mod1(5i, 6) for i in 1:40]
    x, y = [sin(i) for i in 1:40], [cos(i) for i in 1:40]
    k = prepare(guarded_gather)
    @test calls(k, :_plate_hoist_guard) && calls(k, :_cell_array_gather)
    @test k(alpha, idx, x, y, 0.4, 1.3) ≈
        sum(@. -log(1.3) - abs2(y - (alpha[idx] + 0.4 * x)))
    @test_throws DomainError k(alpha, idx, x, y, 0.4, -1.0)
    @test_throws BoundsError k(alpha, [7], x[1:1], y[1:1], 0.4, 1.3)
    guarded_gather_bytes(k, 4)
    @test guarded_gather_bytes(k, 4) == guarded_gather_bytes(k, 4096)

    xs, ys = [x[5c-4:5c] for c in 1:8], [y[5c-4:5c] for c in 1:8]
    k = prepare(guarded_cell_matrix)
    @test calls(k, :_plate_hoist_guard) && calls(k, :_cell_array_hcat)
    @test k(xs, ys, 0.4, 0) ≈ sum(1:8) do c
        -sum(abs2, ys[c] .- (0.4 .+ xs[c])) - sum(abs2, ys[c] .- xs[c])
    end
    single = [[0.3], [-0.2]]
    for count in 0:2
        mass(entry) = (count == 0 ? 0.0 : count * log1p(abs2(entry))) + (count == 1 ? 0.0 : entry)
        @test k(single, single, 0.4, count) ≈ sum(v -> mass(0.4 + v[1]) + mass(v[1]), single)
    end
    guarded_matrix_bytes(k, 4)
    @test guarded_matrix_bytes(k, 4) == guarded_matrix_bytes(k, 64)
end

# Embedding a kernel moves its recipes' positions, which the locals of its
# inlined statements carry; a program the kernel holds moves them too.
@testset "an embedded program's inlined statements name the moved recipe" begin
    RK = ReactiveKernels
    # As `_inline_source_form` writes it: the bindings in a block.
    local_name = Symbol("#x#op3")
    inlined = Expr(:let, Expr(:block, Expr(:(=), local_name, :a)),
                   Expr(:call, :(__callables__[4]), local_name))
    program = RK._PlateProgram(Expr(:function, Expr(:tuple, :__callables__, :a),
        Expr(:block, Expr(:(=), :first_value, inlined), nothing)))
    moved = RK._rewrite_embedded(program, Dict{Symbol,Any}(), 10)
    statement = only(ex for ex in moved.ast.args[2].args if Meta.isexpr(ex, :(=)))
    @test RK._inline_statement_call(statement.args[2]) == (13, Any[:a])
    @test statement.args[2].args[2] == Expr(:call, :(__callables__[14]), Symbol("#x#op13"))
end

# One column of a matrix read at an integer vector, `A[I, k]`: a group effect's
# margin read per row, the statement BRM names (`ranef = b[g_level, 1]`). Read
# by a dotted sum it borrows the column, as a linear gather borrows its vector,
# so naming it allocates what the inline `a .+ B[I, 2] .+ h` allocates (snag
# named-gather-in-8053df1a).
@kernel column_gather_named(B::Matrix{Float64}, I::Vector{Int}, h::Vector{Float64},
                            y::Vector{Float64}, a::Float64) = begin
    r = B[I, 2]
    eta = .+(a, r, h)
    terms = plate(eta, y) do e, yi
        abs2(yi - e)
    end
    total = sum(terms)
    return total
end
@kernel column_gather_inline(B::Matrix{Float64}, I::Vector{Int}, h::Vector{Float64},
                             y::Vector{Float64}, a::Float64) = begin
    eta = .+(a, B[I, 2], h)
    terms = plate(eta, y) do e, yi
        abs2(yi - e)
    end
    total = sum(terms)
    return total
end
# A column gather returned whole stays the owned copy that was authored.
@kernel column_gather_escapes(B::Matrix{Float64}, I::Vector{Int}) = begin
    r = B[I, 2]
    return r
end
column_gather_data(n) = (reshape(collect(range(-1.0, 1.0; length=12)), 6, 2),
    [mod1(5i, 6) for i in 1:n], [0.1 * sin(i) for i in 1:n], [0.2 * cos(i) for i in 1:n])
column_gather_value(B, I, h, y, a) = sum(abs2, y .- (a .+ B[I, 2] .+ h); init=0.0)
column_gather_a(B, I, h, y, a) = -2sum(y .- (a .+ B[I, 2] .+ h); init=0.0)
function column_gather_B(B, I, h, y, a)
    residual = y .- (a .+ B[I, 2] .+ h)
    gradient = zero(B)
    for (row, level) in enumerate(I)
        gradient[level, 2] -= 2residual[row]
    end
    gradient
end
function column_gather_bytes(kernel, n)
    B, I, h, y = column_gather_data(n)
    k = prepare(kernel)
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), B, I, h, y, 0.3; active=:a)
    k(B, I, h, y, 0.3), ad_gradient(ad, B, I, h, y, 0.3)
    ((@allocated k(B, I, h, y, 0.3)), (@allocated ad_gradient(ad, B, I, h, y, 0.3)))
end

@testset "a matrix-column gather read only entry by entry borrows its column" begin
    B = reshape(collect(range(-1.0, 1.0; length=12)), 6, 2)
    rows = [6, 1, 1, 4]
    borrowed = ReactiveKernels._cell_array_gather(B, rows, 2)
    @test borrowed isa SubArray{Float64,1,Matrix{Float64},Tuple{Vector{Int},Int},false}
    @test borrowed == B[rows, 2]
    @test parent(borrowed) === B
    @test isempty(ReactiveKernels._cell_array_gather(B, Int[], 2))
    # Every index is checked at the gather, as `B[rows, k]` checks it.
    @test_throws BoundsError ReactiveKernels._cell_array_gather(B, [1, 7], 2)
    @test_throws BoundsError ReactiveKernels._cell_array_gather(B, [0], 1)
    @test_throws BoundsError ReactiveKernels._cell_array_gather(B, rows, 3)
    # Unit ranges and whole axes borrow the same way (the next testset); a
    # mask is Julia's indexing, a fresh array.
    @test ReactiveKernels._cell_array_gather(B, 2:3, 1) == B[2:3, 1]
    @test ReactiveKernels._cell_array_gather(B, rows, 1:2) == B[rows, 1:2]
    @test ReactiveKernels._cell_array_gather(B, [true, false, true, false, false, true], 2) ==
        [B[1, 2], B[3, 2], B[6, 2]]
    @test ReactiveKernels._cell_array_gather(B, [true, false, true, false, false, true], 2) isa
        Vector{Float64}

    named = prepare(column_gather_named)
    inline = prepare(column_gather_inline)
    @test occursin("_cell_array_gather", string(code_expr(named)))
    for n in (0, 1, 9)
        B, I, h, y = column_gather_data(n)
        saved = deepcopy((B, I, h, y))
        @test named(B, I, h, y, 0.3) ≈ column_gather_value(B, I, h, y, 0.3)
        @test named(B, I, h, y, 0.3) == inline(B, I, h, y, 0.3)
        for k in (named, inline)
            ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), B, I, h, y, 0.3; active=:a)
            @test ad_gradient(ad, B, I, h, y, 0.3) ≈ column_gather_a(B, I, h, y, 0.3)
            # The borrowed column's cotangent scatters to the matrix it reads.
            ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), B, I, h, y, 0.3; active=:B)
            @test ad_gradient(ad, B, I, h, y, 0.3) ≈ column_gather_B(B, I, h, y, 0.3)
        end
        @test (B, I, h, y) == saved
    end
    B, _, h, y = column_gather_data(3)
    @test_throws BoundsError named(B, [1, 7, 2], h, y, 0.3)
    @test_throws BoundsError named(B[:, 1:1], [1, 2, 3], h, y, 0.3)
    # Neither spelling allocates more for more rows, in the value or in its
    # gradient, and the named value allocates what the inline one does.
    @test column_gather_bytes(column_gather_named, 8) == column_gather_bytes(column_gather_named, 80)
    @test column_gather_bytes(column_gather_inline, 8) == column_gather_bytes(column_gather_inline, 80)
    @test first(column_gather_bytes(column_gather_named, 80)) ==
        first(column_gather_bytes(column_gather_inline, 80))
    escapes = prepare(column_gather_escapes)
    @test !occursin("_cell_array_gather", string(code_expr(escapes)))
    @test escapes(B, [2, 2, 5]) == B[[2, 2, 5], 2]
    @test escapes(B, [2, 2, 5]) isa Vector{Float64}
end

# A whole column of a matrix, `P[:, t]`: one predictor's column of a product
# several predictors share, the statement BRM names
# (`pop_<target> = pop_<columns>[:, t]`). Read by a dotted sum it borrows the
# column like every gather of a dense floating array whose indices are
# positions, whole axes, unit ranges or integer vectors, so naming it allocates
# what the inline `a .+ P[:, t] .+ h` allocates (snag
# cell-array-gathe-9104f7a5: Julia's `P[:, t]` copied the column, and native
# Enzyme's reverse kept a second vector for the copy's cotangent).
@kernel whole_column_named(X::Matrix{Float64}, W::Matrix{Float64}, h::Vector{Float64},
                           y::Vector{Float64}, a::Float64) = begin
    P = X * W
    left = P[:, 1]
    right = P[:, 2]
    eta = .+(a, left, h)
    zeta = .+(a, right, h)
    terms = plate(eta, zeta, y) do e, z, yi
        abs2(yi - e) + abs2(yi - z)
    end
    total = sum(terms)
    return total
end
@kernel whole_column_inline(X::Matrix{Float64}, W::Matrix{Float64}, h::Vector{Float64},
                            y::Vector{Float64}, a::Float64) = begin
    P = X * W
    eta = .+(a, P[:, 1], h)
    zeta = .+(a, P[:, 2], h)
    terms = plate(eta, zeta, y) do e, z, yi
        abs2(yi - e) + abs2(yi - z)
    end
    total = sum(terms)
    return total
end
# A block of rows of one column, and one row, are gathers of the same kind.
@kernel column_block_named(B::Matrix{Float64}, rows::UnitRange{Int}, h::Vector{Float64},
                           y::Vector{Float64}, a::Float64) = begin
    r = B[rows, 2]
    eta = .+(a, r, h)
    terms = plate(eta, y) do e, yi
        abs2(yi - e)
    end
    total = sum(terms)
    return total
end
@kernel matrix_row_named(B::Matrix{Float64}, row::Int, h::Vector{Float64},
                         y::Vector{Float64}, a::Float64) = begin
    r = B[row, :]
    eta = .+(a, r, h)
    terms = plate(eta, y) do e, yi
        abs2(yi - e)
    end
    total = sum(terms)
    return total
end
# A whole column returned as the result stays the owned copy that was authored.
@kernel whole_column_escapes(B::Matrix{Float64}) = begin
    r = B[:, 2]
    return r
end
whole_column_data(n) = (reshape(collect(range(-1.0, 1.0; length=3n)), n, 3),
    reshape(collect(range(0.2, 0.9; length=6)), 3, 2),
    [0.1 * sin(i) for i in 1:n], [0.2 * cos(i) for i in 1:n])
whole_column_residuals(X, W, h, y, a) = y .- (a .+ X * W .+ h)
whole_column_value(X, W, h, y, a) = sum(abs2, whole_column_residuals(X, W, h, y, a); init=0.0)
whole_column_a(X, W, h, y, a) = -2sum(whole_column_residuals(X, W, h, y, a); init=0.0)
whole_column_W(X, W, h, y, a) = -2 .* (X' * whole_column_residuals(X, W, h, y, a))
function whole_column_bytes(kernel, n)
    X, W, h, y = whole_column_data(n)
    k = prepare(kernel)
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), X, W, h, y, 0.3; active=:W)
    k(X, W, h, y, 0.3), ad_gradient(ad, X, W, h, y, 0.3)
    ((@allocated k(X, W, h, y, 0.3)), (@allocated ad_gradient(ad, X, W, h, y, 0.3)))
end

@testset "a gather of whole axes and unit ranges borrows its source" begin
    gather = ReactiveKernels._cell_array_gather
    B = reshape(collect(range(-1.0, 1.0; length=12)), 6, 2)
    v = collect(0.5:0.5:3.0)
    rows = [6, 1, 1, 4]
    column = gather(B, :, 2)
    @test column isa SubArray{Float64,1,Matrix{Float64},
                              Tuple{Base.Slice{Base.OneTo{Int}},Int},true}
    @test column == B[:, 2] && parent(column) === B
    block = gather(B, 2:3, 1)
    @test block isa SubArray{Float64,1,Matrix{Float64},Tuple{UnitRange{Int},Int},true}
    @test block == B[2:3, 1] && parent(block) === B
    row = gather(B, 5, :)
    @test row isa SubArray{Float64,1,Matrix{Float64},
                           Tuple{Int,Base.Slice{Base.OneTo{Int}}},true}
    @test row == B[5, :] && parent(row) === B
    @test gather(v, :) == v && parent(gather(v, :)) === v
    @test gather(v, 2:4) == v[2:4] && parent(gather(v, 2:4)) === v
    @test isempty(gather(v, 3:2)) && isempty(gather(B, 3:2, 1))
    # A gather with several array indices has Julia's shape.
    for indices in ((rows, 1:2), (:, :), (2:3, :), (rows, [2, 1, 2]))
        table = gather(B, indices...)
        @test table isa SubArray{Float64,2,Matrix{Float64}} && parent(table) === B
        @test table == B[indices...]
    end
    # Positions alone read one entry.
    @test gather(B, 5, 2) === B[5, 2]
    @test gather(v, 3) === v[3]
    # Single precision borrows as double precision does.
    @test gather(Float32.(B), :, 1) isa SubArray{Float32,1,Matrix{Float32}}
    # Every index is checked at the gather, as Julia's indexing checks it.
    @test_throws BoundsError gather(B, :, 3)
    @test_throws BoundsError gather(B, :, 0)
    @test_throws BoundsError gather(B, 0:2, 1)
    @test_throws BoundsError gather(B, 5:7, 1)
    @test_throws BoundsError gather(B, 7, :)
    @test_throws BoundsError gather(v, 2:7)
    @test_throws BoundsError gather(B, 7, 1)
    # Every other source or index is Julia's indexing, a fresh array: a mask,
    # a stepped range, one index into a matrix, integers of another width, an
    # integer matrix and a view.
    for (source, indices) in ((B, ([true, false, true, false, false, true], 2)),
                              (B, (1:2:5, 1)), (B, (rows,)), (B, (:,)),
                              (B, (Int32[2, 3], 1)), (B, (0x02:0x03, 1)),
                              (collect(reshape(1:12, 6, 2)), (:, 2)),
                              (view(B, :, 1:2), (:, 2)), (view(v, 1:4), (2:3,)))
        copied = gather(source, indices...)
        @test copied == source[indices...]
        @test copied isa Array
    end

    named = prepare(whole_column_named)
    inline = prepare(whole_column_inline)
    @test count("_cell_array_gather", string(code_expr(named))) == 2
    for n in (0, 1, 9)
        X, W, h, y = whole_column_data(n)
        saved = deepcopy((X, W, h, y))
        @test named(X, W, h, y, 0.3) ≈ whole_column_value(X, W, h, y, 0.3)
        @test named(X, W, h, y, 0.3) == inline(X, W, h, y, 0.3)
        for k in (named, inline)
            ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), X, W, h, y, 0.3; active=:a)
            @test ad_gradient(ad, X, W, h, y, 0.3) ≈ whole_column_a(X, W, h, y, 0.3)
            # Each borrowed column's cotangent reaches the product it reads.
            ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), X, W, h, y, 0.3; active=:W)
            @test ad_gradient(ad, X, W, h, y, 0.3) ≈ whole_column_W(X, W, h, y, 0.3)
        end
        @test (X, W, h, y) == saved
    end
    X, W, h, y = whole_column_data(4)
    # A product with one column has no second column to read.
    @test_throws BoundsError named(X, W[:, 1:1], h, y, 0.3)
    # A value call allocates what the inline spelling allocates, and neither
    # the value nor its gradient allocates more per row than the inline one:
    # the product is the only array either of them makes.
    named_bytes = [whole_column_bytes(whole_column_named, n) for n in (8, 80)]
    inline_bytes = [whole_column_bytes(whole_column_inline, n) for n in (8, 80)]
    @test first.(named_bytes) == first.(inline_bytes)
    @test named_bytes[2] .- named_bytes[1] == inline_bytes[2] .- inline_bytes[1]

    # A block of rows and one row borrow the same way.
    B = reshape(collect(range(-1.0, 1.0; length=24)), 6, 4)
    h = [0.1, -0.2, 0.3, 0.05]; y = [0.4, 0.1, -0.3, 0.2]
    block = prepare(column_block_named)
    @test occursin("_cell_array_gather", string(code_expr(block)))
    @test block(B, 2:5, h, y, 0.3) ≈ sum(abs2, y .- (0.3 .+ B[2:5, 2] .+ h))
    ad = prepare_ad(block, AutoEnzyme(; mode=Enzyme.Reverse), B, 2:5, h, y, 0.3; active=:B)
    expected = zero(B); expected[2:5, 2] .= -2 .* (y .- (0.3 .+ B[2:5, 2] .+ h))
    @test ad_gradient(ad, B, 2:5, h, y, 0.3) ≈ expected
    @test_throws BoundsError block(B, 4:7, h, y, 0.3)
    row = prepare(matrix_row_named)
    @test occursin("_cell_array_gather", string(code_expr(row)))
    @test row(B, 3, h, y, 0.3) ≈ sum(abs2, y .- (0.3 .+ B[3, :] .+ h))
    ad = prepare_ad(row, AutoEnzyme(; mode=Enzyme.Reverse), B, 3, h, y, 0.3; active=:B)
    expected = zero(B); expected[3, :] .= -2 .* (y .- (0.3 .+ B[3, :] .+ h))
    @test ad_gradient(ad, B, 3, h, y, 0.3) ≈ expected
    @test_throws BoundsError row(B, 7, h, y, 0.3)

    escapes = prepare(whole_column_escapes)
    @test !occursin("_cell_array_gather", string(code_expr(escapes)))
    owned = escapes(B)
    @test owned == B[:, 2] && owned isa Vector{Float64}
    owned[1] = 99.0
    @test B[1, 2] != 99.0
end

# A mean-precision pair over a composed predictor, the shapes a logit-mean Beta
# or beta-binomial reads: `mu .* phi` and `(1 .- mu) .* phi`. The stable form of
# the complement (`_rk_one_minus_of`, `stable_rewrites.jl`) is total arithmetic
# like the difference it replaces, so both shapes stay entries the plate's
# cells compute, and the composed `eta` they read joins each of them as one
# fused dotted call: no row-length vector per call (snag
# named-gather-in-8053df1a; RK 0.1.409 to 0.1.423 stored the second shape).
const complement_logistic = ReactiveKernels.LogExpFunctions.logistic
@kernel complement_shapes(B::Matrix{Float64}, I::Vector{Int}, h::Vector{Float64},
                          y::Vector{Float64}, a::Float64, phi::Float64) = begin
    r = B[I, 1]
    eta = .+(a, r, h)
    mu = complement_logistic.(eta)
    first_shape = mu .* phi
    second_shape = (1 .- mu) .* phi
    terms = plate(y, first_shape, second_shape) do yi, ai, bi
        if ai > 0 && bi > 0
            yi * log(ai) + (1 - yi) * log(bi)
        else
            -Inf
        end
    end
    total = sum(terms)
    return total
end
# A function that can throw is stored, with the composed operand it reads
# computed where it is read instead of stored first.
@kernel stored_over_composed(B::Matrix{Float64}, I::Vector{Int}, h::Vector{Float64},
                             a::Float64) = begin
    r = B[I, 1]
    eta = .+(a, r, h)
    m = log1p.(abs2.(eta))
    terms = plate(m) do mi
        2mi
    end
    total = sum(terms)
    return total
end
function complement_value(B, I, h, y, a, phi)
    mu = complement_logistic.(a .+ B[I, 1] .+ h)
    sum(y .* log.(mu .* phi) .+ (1 .- y) .* log.((1 .- mu) .* phi); init=0.0)
end
complement_a(B, I, h, y, a, phi) = sum(y .- complement_logistic.(a .+ B[I, 1] .+ h); init=0.0)
function complement_bytes(n)
    B, I, h, y = column_gather_data(n)
    y = abs.(y)
    k = prepare(complement_shapes)
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), B, I, h, y, 0.3, 4.0; active=:a)
    k(B, I, h, y, 0.3, 4.0), ad_gradient(ad, B, I, h, y, 0.3, 4.0)
    ((@allocated k(B, I, h, y, 0.3, 4.0)), (@allocated ad_gradient(ad, B, I, h, y, 0.3, 4.0)))
end
function stored_over_composed_bytes(n)
    B, I, h, _ = column_gather_data(n)
    k = prepare(stored_over_composed)
    k(B, I, h, 0.3)
    @allocated k(B, I, h, 0.3)
end

@testset "a stable complement and its composed operand stay entries of the plate" begin
    k = prepare(complement_shapes)
    @test occursin("_rk_one_minus_of", string(code_expr(k)))
    for n in (0, 1, 9)
        B, I, h, y = column_gather_data(n)
        y = abs.(y)
        @test k(B, I, h, y, 0.3, 4.0) ≈ complement_value(B, I, h, y, 0.3, 4.0)
        ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), B, I, h, y, 0.3, 4.0; active=:a)
        @test ad_gradient(ad, B, I, h, y, 0.3, 4.0) ≈ complement_a(B, I, h, y, 0.3, 4.0)
    end
    # The stable form stays finite where the written difference is zero.
    B, I, h, y = column_gather_data(4)
    @test isfinite(k(B, I, h, abs.(y), 60.0, 4.0))
    # Neither the value nor its gradient allocates more for more rows.
    @test complement_bytes(8) == complement_bytes(80)

    stored = prepare(stored_over_composed)
    B, I, h, _ = column_gather_data(9)
    @test stored(B, I, h, 0.3) ≈ 2sum(log1p.(abs2.(0.3 .+ B[I, 1] .+ h)))
    ad = prepare_ad(stored, AutoEnzyme(; mode=Enzyme.Reverse), B, I, h, 0.3; active=:a)
    @test ad_gradient(ad, B, I, h, 0.3) ≈
        sum(4 .* (0.3 .+ B[I, 1] .+ h) ./ (1 .+ abs2.(0.3 .+ B[I, 1] .+ h)))
    # One stored vector, the function's own result: the composed operand is
    # not stored before it.
    @test stored_over_composed_bytes(80) - stored_over_composed_bytes(8) <= 8 * (80 - 8) + 64
end

# A summed plate whose cell is its lane's entry reads the composed value in the
# running total itself, a name the plate assigns twice (seed, then each cell).
@kernel lane_entry_total(b::Vector{Vector{Float64}}, s::Float64) = begin
    values = plate(eachindex(b)) do g
        m = s .* b[g]
        terms = plate(m) do mi
            mi
        end
        sum(terms)
    end
    total = sum(values)
    return total
end
@kernel gather_entry_total(w::Vector{Float64}, rows::Vector{Vector{Int}}, s::Float64) = begin
    scaled = s .* w
    values = plate(eachindex(rows)) do g
        c = scaled[rows[g]]
        terms = plate(c) do ci
            ci
        end
        sum(terms)
    end
    total = sum(values)
    return total
end

@testset "a running total that reads a composed lane keeps its seed" begin
    b = [[0.2, 0.4], Float64[], [1.0]]
    k = prepare(lane_entry_total)
    @test k(b, 0.5) ≈ 0.5 * 1.6
    ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), b, 0.5; active=:s)
    @test ad_gradient(ad, b, 0.5) ≈ 1.6
    w = [0.1, 0.2, 0.3, 0.4]; rows = [[1, 4], Int[], [2, 2, 3]]
    g = prepare(gather_entry_total)
    @test g(w, rows, 2.0) ≈ 2.0 * (0.5 + 0.7)
    adg = prepare_ad(g, AutoEnzyme(; mode=Enzyme.Reverse), w, rows, 2.0; active=:s)
    @test ad_gradient(adg, w, rows, 2.0) ≈ 1.2
end

# A cell made of a chain of statements, each reading the one before
# (`m_k = m_{k-1} .+ q[k] .* xs[k][g]`), composes into recipes that hold each
# other. Unbounded, their types nested as deeply as the chain was long, and
# Julia's and Enzyme's inference overflowed the stack on about a hundred
# statements (snag plate-cell-with-b361c7c2). A recipe past
# `_CELL_RECIPE_DEPTH` levels is stored at its statement instead.
macro chain_lane(name, length)
    m(k) = Symbol(:m, k)
    statements = [:($(m(1)) = off[g] .+ q[1] .* xs[1][g]);
                  [:($(m(k)) = $(m(k - 1)) .+ q[$k] .* xs[$k][g]) for k in 2:length]]
    esc(:(@kernel $name(xs::Vector{Vector{Vector{Float64}}}, y::Vector{Vector{Float64}},
                        off::Vector{Float64}, q::Vector{Float64}) = begin
        values = plate(eachindex(y)) do g
            $(statements...)
            terms = plate($(m(length)), y[g]) do mi, yi
                abs2(yi - mi)
            end
            sum(terms)
        end
        total = sum(values)
        return total
    end))
end
@chain_lane chain_lane8 8
@chain_lane chain_lane80 80

@testset "a chain of composed statements keeps every recipe within the depth bound" begin
    RK = ReactiveKernels
    # Each step composes over the one before until the bound, where the value
    # is stored and the next step composes over the stored array afresh.
    x = [0.5, -1.0, 2.0]
    a = x; deepest = 0; stored = 0
    for k in 1:3RK._CELL_RECIPE_DEPTH
        a = RK._cell_array_broadcast(Base.broadcasted(+, a, x))
        deepest = max(deepest, RK._cell_recipe_depth(typeof(a)))
        stored += a isa Vector{Float64}
        @test a[2] == -(k + 1)
    end
    # Each step adds two levels: its recipe and its broadcast.
    @test RK._CELL_RECIPE_DEPTH - 1 <= deepest <= RK._CELL_RECIPE_DEPTH
    @test stored >= 2
    @test collect(a) == (3RK._CELL_RECIPE_DEPTH + 1) .* x
    # A shallow composed operand joins its reader as one fused dotted call; a
    # deeper one stays a recipe of its own, so Base's broadcast never nests a
    # whole chain (whose Enzyme reverse then compiles far too slowly).
    b = RK._cell_array_broadcast(Base.broadcasted(+, x, x))
    b = RK._cell_array_broadcast(Base.broadcasted(+, b, x))
    @test b.broadcast.args[1] isa Base.Broadcast.Broadcasted
    for _ in 1:2
        b = RK._cell_array_broadcast(Base.broadcasted(+, b, x))
    end
    @test b.broadcast.args[1] isa RK._CellBroadcast
    @test collect(b) == 5 .* x
    # A concatenation of composed recipes is bounded the same way.
    c = RK._cell_array_hcat(a, x)
    for k in 1:RK._CELL_RECIPE_DEPTH
        c = RK._cell_array_hcat(c, x)
        @test RK._cell_recipe_depth(typeof(c)) <= RK._CELL_RECIPE_DEPTH
    end
    @test c == hcat(collect(a), fill(x, RK._CELL_RECIPE_DEPTH + 1)...)

    # On Julia 1.12, registered Enzyme rebuilds the shared lengths of a long chain
    # over and over when it sizes a cache. Its first gradient needed 1.5 GB for 16
    # statements, passed 5 GB for 32 and 12.5 GB for 80, and did not finish: more
    # than a GitHub machine has, so no test file after this one ran. The long
    # chain's gradient therefore waits for Enzyme's `available_loop_bounds`.
    long_gradient = VERSION < v"1.12" || isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:available_loop_bounds)
    lens = [3, 1, 0, 5]
    for (length, spec) in ((8, chain_lane8), (80, chain_lane80))
        xs = [[[0.01k * g + 0.1j for j in 1:lens[g]] for g in eachindex(lens)] for k in 1:length]
        y = [[0.2j - 0.1g for j in 1:lens[g]] for g in eachindex(lens)]
        off = collect(0.1 .* eachindex(lens))
        q = 0.05 .* sin.(1:length)
        k = prepare(spec; type_stability=:error)
        @test occursin("_cell_array_broadcast", string(code_expr(k)))
        @test k(xs, y, off, q) ≈ wide_lane_value(xs, y, off, q)
        if length > 8 && !long_gradient
            @test_skip "the gradient of $length statements"
            continue
        end
        ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), xs, y, off, q;
                        active=:q, type_stability=:error)
        @test ad_gradient(ad, xs, y, off, q) ≈ wide_lane_q(xs, y, off, q)
    end
end

@kernel literal_row_gather(P::Vector{Matrix{Float64}}, y::Vector{Vector{Float64}},
                           len::Vector{Int}, s::Float64) = begin
    values = plate(eachindex(P)) do t
        Pt = P[t]
        r = Pt[1, 1:len[t]]
        m = s .* r
        terms = plate(m, y[t]) do mi, yi
            abs2(yi - mi)
        end
        sum(terms)
    end
    total = sum(values)
    return total
end
@kernel rank3_gather(A::Array{Float64,3}, idx, y::Vector{Vector{Float64}}, s::Float64) = begin
    values = plate(eachindex(y)) do g
        r = A[idx[g], 1, 2]
        m = s .* r
        terms = plate(m, y[g]) do mi, yi
            abs2(yi - mi)
        end
        sum(terms)
    end
    total = sum(values)
    return total
end

@testset "literal-row, higher-rank, and narrower-integer gathers borrow in place" begin
    k_row = prepare(literal_row_gather; type_stability=:error)
    @test occursin("_cell_array_gather", string(code_expr(k_row)))
    P = [reshape(collect(0.1:0.1:1.2), 2, 6), reshape(collect(-0.5:0.1:0.6), 2, 6)]
    len = [5, 3]
    y = [[0.2, -0.1, 0.4, 0.3, -0.2], [0.5, 0.1, -0.3]]
    s = 0.7
    expected_row = sum(sum(abs2, y[t] .- s .* P[t][1, 1:len[t]]) for t in eachindex(P))
    @test k_row(P, y, len, s) ≈ expected_row
    ad_row = prepare_ad(k_row, AutoEnzyme(; mode=Enzyme.Reverse), P, y, len, s; active=:s)
    expected_grad_row = sum(-2sum(P[t][1, 1:len[t]] .* (y[t] .- s .* P[t][1, 1:len[t]]))
                            for t in eachindex(P))
    @test ad_gradient(ad_row, P, y, len, s) ≈ expected_grad_row
    @test_throws BoundsError k_row(P, [[0.1 for _ in 1:7], y[2]], [7, 3], s)

    k_r3 = prepare(rank3_gather; type_stability=:error)
    @test occursin("_cell_array_gather", string(code_expr(k_r3)))
    A = reshape(collect(0.05:0.05:1.2), 4, 2, 3)
    for idx in ([[1, 3, 4], [2, 1]], [Base.OneTo(3), Base.OneTo(2)], [1:3, 2:4])
        yg = [[0.1 * j for j in 1:length(idx[g])] for g in eachindex(idx)]
        expected = sum(sum(abs2, yg[g] .- s .* A[idx[g], 1, 2]) for g in eachindex(idx))
        @test k_r3(A, idx, yg, s) ≈ expected
        ad_r3 = prepare_ad(k_r3, AutoEnzyme(; mode=Enzyme.Reverse), A, idx, yg, s; active=:s)
        expected_grad = sum(-2sum(A[idx[g], 1, 2] .* (yg[g] .- s .* A[idx[g], 1, 2]))
                            for g in eachindex(idx))
        @test ad_gradient(ad_r3, A, idx, yg, s) ≈ expected_grad
    end
end

# Compiler-effect broadcast composition (`_cell_broadcast_composable`): any
# foldable, non-throwing function composes at its concrete operand element types
# (including `literal_pow`, stable rewrite helpers, user functions, closures,
# and dense integer/Bool/BitArray/range operands), while throwing, effectful,
# inconsistent, or mutable-Ref operands keep eager materialization and world
# invalidation tracks method redefinitions.
cell_effect_total(u) = u > 0 ? u * u + 1.0 : -u
cell_effect_throw(u) = u < 0 ? error("negative") : u
const CELL_EFFECT_REF = Ref(1.0)
cell_effect_global(u) = u + CELL_EFFECT_REF[]
const CELL_EFFECT_COUNT = Ref(0)
cell_effect_mutate(u) = (CELL_EFFECT_COUNT[] += 1; u)
cell_effect_unstable(u) = u > 0 ? u : 0

cell_world_inner(x::Real) = x * x + 1.0
cell_world_outer(x) = cell_world_inner(x)
const BEFORE_CELL_EFFECT_WORLD = Base.get_world_counter()
cell_world_inner(x::Float64) = x < 0 ? error("world-changed") : x

@kernel effect_pow2(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = (y .- a) .^ 2
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_divexp(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = (y .- a) ./ exp(phi)
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_inv(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = inv.(y .- a)
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_minmax(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = max.(min.(y .- a, 0.5), -0.5)
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_tanh(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = tanh.(y .- a)
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_user(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = cell_effect_total.(y .- a)
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_expm1(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = exp.(y .- a) .- 1
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_invexp(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = 1 ./ exp.(y .- a)
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_sqrtexp(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = sqrt.(exp.(y .- a))
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_intvec(y::Vector{Float64}, k::Vector{Int}, a::Float64, phi::Float64) = begin
    q = (y .- a .* k) .^ 2
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_bitvec(y::Vector{Float64}, m::BitVector, a::Float64, phi::Float64) = begin
    q = m .* (y .- a)
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_boolvec(y::Vector{Float64}, m::Vector{Bool}, a::Float64, phi::Float64) = begin
    q = m .* (y .- a)
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_ifelse(y::Vector{Float64}, a::Float64, phi::Float64) = begin
    q = ifelse.(y .> a, y .- a, 0.0)
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_float_conv(y::Vector{Float64}, k::Vector{Int}, a::Float64, phi::Float64) = begin
    q = Float64.(k) .* a .+ y
    lp = plate(y, q) do yi, qi; yi * phi - qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_throw_eager(x::Vector{Float64}, y::Vector{Float64}) = begin
    q = cell_effect_throw.(x)
    lp = plate(y, q) do yi, qi; yi * qi; end
    total::Float64 = sum(lp)
    return total
end
@kernel effect_sqrt_eager(x::Vector{Float64}, y::Vector{Float64}) = begin
    q = sqrt.(x)
    lp = plate(y, q) do yi, qi; yi * qi; end
    total::Float64 = sum(lp)
    return total
end

# A plate's loop over a composed column reads each row's entry with a marked
# index, an `Int` or a `CartesianIndex`. The read checked the bounds once more
# inside the column, so on Julia 1.12 the loop was no vector code and a log
# density alone took more instructions than with its gradient.
@testset "a marked read of a composed column cannot throw" begin
    RK = ReactiveKernels
    x = [0.2, 0.8, 1.5]
    wide = Base.broadcasted(+, (Base.broadcasted(*, x, k) for k in 1:40)...)
    marked(a, i) = @inbounds a[i]
    for bc in (Base.broadcasted(+, x, [10.0]), Base.broadcasted(+, [3, 1, 2], Base.broadcasted(*, 0.5, x)), wide)
        a = RK._cell_array_broadcast(bc)
        @test a isa RK._CellBroadcast{Float64,1}
        expected = [sum(Base.Broadcast._broadcast_getindex(b, CartesianIndex(i)) for b in bc.args) for i in 1:3]
        @test [a[i] for i in 1:3] ≈ expected
        @test [a[CartesianIndex(i)] for i in 1:3] == [a[i] for i in 1:3] == [marked(a, i) for i in 1:3]
        for i in (0, 4)
            @test_throws BoundsError a[i]
            @test_throws BoundsError a[CartesianIndex(i)]
        end
        # `--check-bounds=yes` checks marked reads too.
        Base.JLOptions().check_bounds == 1 && continue
        for I in (Int, CartesianIndex{1})
            code = sprint((io, t) -> InteractiveUtils.code_llvm(io, marked, t; debuginfo = :none), (typeof(a), I))
            @test !occursin("boundserror", code) && !occursin("bounds_error", code)
        end
    end
end

@testset "effect-proven total broadcasts and integer/Bool operands compose into cells" begin
    RK = ReactiveKernels
    x = [0.2, 0.8, 1.5, -0.4]
    k_int = Int[1, 2, 0, 3]
    k_i32 = Int32[1, 2, 0, 3]
    m_bit = BitVector([true, false, true, false])
    m_bool = Bool[true, false, true, false]
    clos = let c = 2.5; u -> c * u + 1.0 end

    # Composable broadcasts return concrete `_CellBroadcast` with concrete inference.
    for bc in (
        Base.broadcasted(Base.literal_pow, ^, Base.broadcasted(-, x, 0.3), Val(2)),
        Base.broadcasted(Base.literal_pow, ^, x, Val(3)),
        Base.broadcasted(Base.literal_pow, ^, x, Val(-1)),
        Base.broadcasted(inv, x),
        Base.broadcasted(min, x, 0.5),
        Base.broadcasted(max, x, -0.5),
        Base.broadcasted(tanh, x),
        Base.broadcasted(cosh, x),
        Base.broadcasted(atan, x),
        Base.broadcasted(muladd, x, 2.0, 1.0),
        Base.broadcasted(clamp, x, -0.5, 0.5),
        Base.broadcasted(cell_effect_total, x),
        Base.broadcasted(clos, x),
        Base.broadcasted(expm1, x),
        Base.broadcasted(RK.rk_log1pexp, x),
        Base.broadcasted(RK._rk_div_by_of, Base.broadcasted(-, x, 0.3), RK._RwFn(RK._native_exp), 0.4),
        Base.broadcasted(RK._rk_inv_of, RK._RwFn(exp), x),
        Base.broadcasted(RK._rk_sqrt_of, RK._RwFn(exp), x),
        Base.broadcasted(RK._rk_log_of, RK._RwFn(exp), x),
        Base.broadcasted(RK._rk_minus_one_of, RK._RwFn(exp), x, 1),
        Base.broadcasted(RK._rk_log1p_of, RK._RwFn(exp), x),
        Base.broadcasted(RK._rk_log_of, RK._RwFn(RK.LogExpFunctions.logistic), x),
        Base.broadcasted(RK._rk_log1p_neg_of, RK._RwFn(RK.LogExpFunctions.logistic), x),
        Base.broadcasted(+, x, k_int),
        Base.broadcasted(+, x, k_i32),
        Base.broadcasted(*, m_bit, x),
        Base.broadcasted(*, m_bool, x),
        Base.broadcasted(+, x, view(reshape(vcat(k_int, k_int), 4, 2), :, 1)),
        Base.broadcasted(*, view(m_bit, 1:4), x),
        Base.broadcasted(+, x, 1:4),
        Base.broadcasted(+, x, Base.OneTo(4)),
        Base.broadcasted(Float64, k_int),
        Base.broadcasted(ifelse, Base.broadcasted(>, x, 0.0), x, 0.0),
    )
        @test RK._cell_broadcast_composable(bc)
        @test only(Base.return_types(RK._cell_broadcast_composable, Tuple{typeof(bc)})) === Bool
        composed = RK._cell_array_broadcast(bc)
        @test composed isa RK._CellBroadcast{Float64,1}
        @test collect(composed) == Base.materialize(bc)
    end

    # Singleton refs in `literal_pow` are replaced by immutable `_CellSingletonRef`.
    pow_bc = RK._cell_array_broadcast(Base.broadcasted(Base.literal_pow, ^, x, Val(2)))
    @test pow_bc.broadcast.args[1] isa RK._CellSingletonRef{typeof(^)}
    @test pow_bc.broadcast.args[3] isa RK._CellSingletonRef{Val{2}}

    # Throwing, impure, global-reading, mutable-Ref, type-unstable, or abstract-array
    # broadcasts keep eager materialization.
    xp = [0.2, 0.8, 1.5, 2.0]
    for bc in (
        Base.broadcasted(log, xp),
        Base.broadcasted(sqrt, xp),
        Base.broadcasted(log1p, xp),
        Base.broadcasted(sin, xp),
        Base.broadcasted(^, xp, 0.5),
        Base.broadcasted(Int, [1.0, 2.0]),
        Base.broadcasted(+, x, Base.broadcasted(div, k_int, Int[1, 1, 1, 1])),
        Base.broadcasted(RK._rk_log_of, RK._RwFn(sin), xp),
        Base.broadcasted(RK._rk_log1p_neg_of, RK._RwFn(exp), [-0.5, -0.2]),
        Base.broadcasted(cell_effect_throw, xp),
        Base.broadcasted(cell_effect_global, x),
        Base.broadcasted(cell_effect_mutate, x),
        Base.broadcasted(cell_effect_unstable, x),
        Base.broadcasted(+, x, Ref(2.0)),
        Base.broadcasted(+, x, Union{Float64,Int}[1.0, 2, 3.0, 4]),
    )
        @test !RK._cell_broadcast_composable(bc)
        mat = RK._cell_array_broadcast(bc)
        @test !(mat isa RK._CellArray)
        @test mat == Base.materialize(bc)
    end

    # `hcat` over BitArrays produces a BitMatrix, not Matrix{Bool}, so it must not
    # claim Matrix{Bool} via _CellHcat; mixed float/BitVector hcat still composes.
    @test RK._cell_array_hcat(m_bit, m_bit) isa BitMatrix
    @test RK._cell_array_hcat(m_bit, x) isa RK._CellHcat{Float64}

    # World-age invalidation: a proof from an older world must not leak past redefinition.
    world_bc = Base.broadcasted(cell_world_outer, x)
    @test Base.invoke_in_world(BEFORE_CELL_EFFECT_WORLD, RK._cell_broadcast_composable, world_bc)
    @test !RK._cell_broadcast_composable(world_bc)

    # End-to-end kernels: primal + Enzyme Reverse parity, type stability, and 0 B/row.
    a, phi = 0.3, 0.4
    _effect_call_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); @allocated f(args...))
    function _check_kernel_3(spec, ref_fn)
        k = prepare(spec; type_stability=:error)
        @test occursin("_cell_array_broadcast", string(code_expr(k)))
        bytes = Tuple{Int,Int}[]
        for n in (8, 80)
            y = [0.35 + 0.6 * sin(i) for i in 1:n]
            @test k(y, a, phi) ≈ ref_fn(y, a, phi) rtol=1e-12
            ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), y, a, phi; active=(:a, :phi))
            g = ad_gradient(ad, y, a, phi)
            h = 1e-6
            ga = (ref_fn(y, a + h, phi) - ref_fn(y, a - h, phi)) / (2h)
            gphi = (ref_fn(y, a, phi + h) - ref_fn(y, a, phi - h)) / (2h)
            @test isapprox(g[1], ga; rtol=1e-5, atol=1e-7)
            @test isapprox(g[2], gphi; rtol=1e-5, atol=1e-7)
            push!(bytes, (_effect_call_bytes(k, y, a, phi),
                          _effect_call_bytes(ad_gradient, ad, y, a, phi)))
        end
        @test bytes[1] == bytes[2]
        @test bytes[2][1] == 0
    end

    _check_kernel_3(effect_pow2, (y, a, phi) -> sum(y .* phi .- (y .- a) .^ 2))
    _check_kernel_3(effect_divexp, (y, a, phi) -> sum(y .* phi .- (y .- a) ./ exp(phi)))
    _check_kernel_3(effect_inv, (y, a, phi) -> sum(y .* phi .- inv.(y .- a)))
    _check_kernel_3(effect_minmax, (y, a, phi) -> sum(y .* phi .- max.(min.(y .- a, 0.5), -0.5)))
    _check_kernel_3(effect_tanh, (y, a, phi) -> sum(y .* phi .- tanh.(y .- a)))
    _check_kernel_3(effect_user, (y, a, phi) -> sum(y .* phi .- cell_effect_total.(y .- a)))
    _check_kernel_3(effect_expm1, (y, a, phi) -> sum(y .* phi .- (exp.(y .- a) .- 1)))
    _check_kernel_3(effect_invexp, (y, a, phi) -> sum(y .* phi .- (1 ./ exp.(y .- a))))
    _check_kernel_3(effect_sqrtexp, (y, a, phi) -> sum(y .* phi .- sqrt.(exp.(y .- a))))
    _check_kernel_3(effect_ifelse, (y, a, phi) -> sum(y .* phi .- ifelse.(y .> a, y .- a, 0.0)))

    for (spec, extra_fn, ref_fn) in (
        (effect_intvec, n -> [mod(i, 4) for i in 1:n], (y, ex, a, phi) -> sum(y .* phi .- (y .- a .* ex) .^ 2)),
        (effect_bitvec, n -> BitVector([isodd(i) for i in 1:n]), (y, ex, a, phi) -> sum(y .* phi .- ex .* (y .- a))),
        (effect_boolvec, n -> Bool[isodd(i) for i in 1:n], (y, ex, a, phi) -> sum(y .* phi .- ex .* (y .- a))),
        (effect_float_conv, n -> [mod(i, 4) for i in 1:n], (y, ex, a, phi) -> sum(y .* phi .- (Float64.(ex) .* a .+ y))),
    )
        k = prepare(spec; type_stability=:error)
        @test occursin("_cell_array_broadcast", string(code_expr(k)))
        bytes = Tuple{Int,Int}[]
        for n in (8, 80)
            y = [0.35 + 0.6 * sin(i) for i in 1:n]
            ex = extra_fn(n)
            @test k(y, ex, a, phi) ≈ ref_fn(y, ex, a, phi) rtol=1e-12
            ad = prepare_ad(k, AutoEnzyme(; mode=Enzyme.Reverse), y, ex, a, phi; active=(:a, :phi))
            g = ad_gradient(ad, y, ex, a, phi)
            h = 1e-6
            ga = (ref_fn(y, ex, a + h, phi) - ref_fn(y, ex, a - h, phi)) / (2h)
            gphi = (ref_fn(y, ex, a, phi + h) - ref_fn(y, ex, a, phi - h)) / (2h)
            @test isapprox(g[1], ga; rtol=1e-5, atol=1e-7)
            @test isapprox(g[2], gphi; rtol=1e-5, atol=1e-7)
            push!(bytes, (_effect_call_bytes(k, y, ex, a, phi),
                          _effect_call_bytes(ad_gradient, ad, y, ex, a, phi)))
        end
        @test bytes[1] == bytes[2]
        @test bytes[2][1] == 0
    end

    # Throwing broadcasts retain their original exception before plate shape errors.
    k_throw = prepare(effect_throw_eager)
    @test_throws ErrorException k_throw([-1.0], Float64[])
    k_sqrt = prepare(effect_sqrt_eager)
    @test_throws DomainError k_sqrt([-1.0], Float64[])
end
end
