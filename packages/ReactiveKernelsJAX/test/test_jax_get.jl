module JAXGetTests

# `get(A, i, default)`, Base's read that is total over indices, and the bounds
# test it makes, `checkbounds(Bool, A, i...)`, in `jax_source` modules. Base's
# definitions reach `eachindex(IndexLinear(), A)`, whose refusal named a call
# the author never wrote (snag jax-source-get-a-16e76e57).

using ReactiveKernels, Test
include("jax_python.jl")

# A superposition: each cell weighs entries of `units`, or zero outside it.
@kernel superposed(units::Vector{Float64}, weights::Vector{Float64}, rows::Vector{Int}) = begin
    n = length(rows) ÷ length(weights)
    cells = plate(1:n, Ref(units), Ref(weights), Ref(rows), Ref(n)) do t, u, w, r, m
        sum((w[j] * get(u, r[(j - 1) * m + t], 0.0) for j in eachindex(w)); init = 0.0)
    end
    total = sum(cells)
    return total
end
# The same read in a helper, at an index computed in the cell.
@traceable lagged_unit(u, t, s) = get(u, t - s, 0.0)
@kernel lagged(units::Vector{Float64}, shifts::Vector{Int}) = begin
    cells = plate(1:length(units), Ref(units), Ref(shifts)) do t, u, s
        sum(lagged_unit(u, t, s[j]) for j in eachindex(s); init = 0.0)
    end
    total = sum(abs2, cells)
    return total
end
# A ragged row in its cell, with a default that is differentiated.
@kernel row_entries(d::Float64, x::Vector{Vector{Float64}}, at::Vector{Int}) = begin
    cells = plate(x, at, Ref(d)) do row, i, e
        2.0 * get(row, i, e) + (checkbounds(Bool, row, i) ? 100.0 : 0.0)
    end
    total = sum(cells)
    return total
end
# One index per axis, and one index in column-major order.
@kernel matrix_entries(A::Matrix{Float64}, i::Int, j::Int, d::Float64) = begin
    value = get(A, (i, j), d) + 10.0 * get(A, i, d)
end
@kernel tested_read(u::Vector{Float64}, i::Int) = begin
    value = checkbounds(Bool, u, i) ? u[i] : -1.0
end
@kernel computed_default(d::Float64, u::Vector{Float64}, i::Int) = begin
    value = get(() -> exp(d), u, i)
end
@kernel promoted(d::Float64, u::Vector{Int}, i::Int) = begin
    value = get(u, i, d)
end
@kernel single(u::Vector{Float32}, i::Int) = begin
    value = get(u, i, 0.0f0)
end
# Entries that are rows, and entries that are records.
@kernel whole_rows(d::Float64, x::Vector{Vector{Float64}}, at::Vector{Int}) = begin
    cells = plate(at, Ref(x), Ref(d)) do i, rows, e
        sum(get(rows, i, [e, e]))
    end
    total = sum(cells)
    return total
end
@kernel records(d::Float64, a::Vector{Float64}, at::Vector{Int}) = begin
    table = plate(a, Ref(d)) do x, e
        (p = x * e, q = x)
    end
    cells = plate(at, Ref(table), Ref(d)) do i, t, e
        z = get(t, i, (p = 0.0, q = 5.0 * e))
        z.p + z.q
    end
    total = sum(cells)
    return total
end
@kernel scanned(u::Vector{Float64}, at::Vector{Int}) = begin
    states = scan(at; init = 0.0) do c, i
        v = 0.5 * c + get(u, i, 1.0)
        (v, v)
    end
    total = sum(states)
    return total
end
# Data alone: `prepare_data` reads `table` and passes the positions.
@kernel prepared_positions(u::Vector{Float64}, table::Vector{Int}, at::Vector{Int}) = begin
    positions = [get(table, i, 1) for i in at]
    total = sum(u[positions])
    return total
end
@kernel linear_entries(A::Matrix{Float64}) = begin
    total = sum(A[i] * i for i in eachindex(IndexLinear(), A))
end
@kernel range_read(u::Vector{Float64}) = begin
    value = sum(get(u, 1:3, 0.0))
end
@kernel partial_index(u::Array{Float64,3}) = begin
    value = get(u, (1, 2), 0.0)
end

function agrees(k, ports, want, args; grad = nothing, data = (), options...)
    bound = NamedTuple{data}(Tuple(args[findfirst(==(p), ports)] for p in data))
    src = isempty(data) ? jax_source(k; have = ports, want, options...) :
          jax_source(k; have = ports, want, data = bound, options...)
    native = prepare(k; have = ports, want)(args...)
    got = rk_jax_evaluate(src, :kernel, args; grad = grad === nothing ? false : :joint,
                          prepare = isempty(data) ? false : :arguments)
    @test got.value ≈ native
    grad === nothing || @test got.joint_value ≈ native && got.grad ≈ grad
end
# The derivative of `superposed` by each unit.
unit_slopes(units, weights, rows) = [sum(weights[(k - 1) ÷ (length(rows) ÷ length(weights)) + 1]
    for (k, r) in enumerate(rows) if r == i; init = 0.0) for i in eachindex(units)]

@testset "jax_source: get(array, index, default)" begin
    units, weights, rows = [0.0, 0.5, 0.3, 0.1], [2.0, 1.0], [1, 2, 3, 4, 0, 0, 1, 2]
    ports = (:units, :weights, :rows)
    bound(r) = string(jax_source(superposed; have = ports, want = :total, data = (; weights, rows = r)))
    # The read selects a number; it is no conditional whose batched form would
    # copy `units` for every cell. The module does not grow with the data.
    source = bound(rows)
    @test occursin("* _rk_get(u, (index,), 0.0)", source)
    @test source == bound(repeat(rows, 50))
    @test_throws "`get` of a `Vector{Float64}` with an index of type `UnitRange{Int64}`" jax_source(
        range_read; have = (:u,), want = :value)
    @test_throws "`get` of a `Array{Float64, 3}` with 2 indices" jax_source(
        partial_index; have = (:u,), want = :value)
    prepared = string(jax_source(prepared_positions; have = (:u, :table, :at), want = :total,
                                 data = (table = [4, 2], at = [1, 7, 2])))
    @test !occursin("_rk_get", prepared) && occursin("positions = prepared[\"positions\"]", prepared)

    if !rk_jax_available()
        @test_skip false
    else
        # Python 3.12 resolves annotations on import. On 3.14 force that lookup too.
        mktempdir() do dir
            write(joinpath(dir, "get_module.py"), source)
            program = raw"""
import sys
sys.path.insert(0, sys.argv[1])
import get_module
import jax
assert get_module._rk_get.__annotations__["return"] is jax.Array
"""
            @test success(pipeline(`$RK_JAX_PYTHON -c $program $dir`; stdout, stderr))
        end
        for r in (rows, [5, 2, 3, 400, -1, 0, 1, 2], zeros(Int, 8)), data in ((), (:weights, :rows))
            agrees(superposed, ports, :total, (units, weights, r); grad = unit_slopes(units, weights, r), data)
        end
        # No entries: every index lies outside, and nothing is read.
        agrees(superposed, ports, :total, (Float64[], weights, rows); grad = Float64[])
        shifts = [0, 1, 3]
        c = [sum(get(units, t - s, 0.0) for s in shifts) for t in eachindex(units)]
        agrees(lagged, (:units, :shifts), :total, (units, shifts);
               grad = [2 * sum(get(c, i + s, 0.0) for s in shifts) for i in eachindex(units)])

        # A row's padding lies outside it, though the padded storage has it.
        x = [[1.0, 2.0, 3.0], Float64[], [4.0]]
        for at in ([3, 1, 2], [1, 0, 1], [4, 2, 3]), options in ((;), (; plate_layout = :chains))
            outside = count(((r, i),) -> !checkbounds(Bool, r, i), zip(x, at))
            agrees(row_entries, (:d, :x, :at), :total, (-7.0, x, at); grad = 2.0 * outside, options...)
        end

        A = [1.0 2.0 3.0; 4.0 5.0 6.0]
        for (i, j) in ((2, 3), (3, 1), (2, 4), (0, 1), (6, 1), (7, 3))
            slopes = [1.0 * ((r, c) == (i, j)) + 10.0 * (r + 2 * (c - 1) == i) for r in 1:2, c in 1:3]
            agrees(matrix_entries, (:A, :i, :j, :d), :value, (A, i, j, -1.0); grad = collect(eachrow(slopes)))
        end
        agrees(matrix_entries, (:A, :i, :j, :d), :value, (zeros(0, 3), 1, 1, -1.0))

        for (u, i) in ((units, 2), (units, 5), (Float64[], 1))
            agrees(tested_read, (:u, :i), :value, (u, i); grad = [Float64(k == i) for k in eachindex(u)])
        end
        agrees(computed_default, (:d, :u, :i), :value, (0.3, units, 2); grad = 0.0)
        agrees(computed_default, (:d, :u, :i), :value, (0.3, units, 9); grad = exp(0.3))
        agrees(promoted, (:d, :u, :i), :value, (0.5, [1, 2], 2); grad = 0.0)
        agrees(promoted, (:d, :u, :i), :value, (0.5, [1, 2], 3); grad = 1.0)
        agrees(promoted, (:d, :u, :i), :value, (0.5, Int[], 1); grad = 1.0)
        agrees(single, (:u, :i), :value, (Float32[1, 2], 2); grad = [0.0, 1.0])
        agrees(whole_rows, (:d, :x, :at), :total, (0.5, x, [1, 9, 3, 2]); grad = 2.0)
        agrees(records, (:d, :a, :at), :total, (0.5, units, [2, 9, 3]); grad = 0.5 + 5.0 + 0.3)
        agrees(scanned, (:u, :at), :total, (units, [1, 0, 4, 5]); grad = [1.875, 0.0, 0.0, 1.5])
        agrees(prepared_positions, (:u, :table, :at), :total, (units, [4, 2], [1, 7, 2]);
               grad = [1.0, 1.0, 0.0, 1.0], data = (:table, :at))
        agrees(linear_entries, (:A,), :total, (A,); grad = [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
    end
end

# `reduce(vcat, cells; init)`: `init` before the cells' entries, also of no cells.
@kernel joined_cells(s::Float64, k::Vector{Int}, u::Vector{Float64}) = begin
    cells = plate(k, Ref(u), Ref(s)) do i, x, e
        e .* x .* i
    end
    flat = reduce(vcat, cells; init = Float64[])
    total = sum(abs2, flat)
    return total
end
@kernel joined_rows(s::Float64, x::Vector{Vector{Float64}}, first_entries::Vector{Float64}) = begin
    cells = plate(x, Ref(s)) do r, e
        e .* r
    end
    flat = reduce(vcat, cells; init = first_entries)
    total = sum(flat .* (1:length(flat)))
    return total
end
@kernel joined_number(x::Vector{Vector{Float64}}) = begin
    total = sum(reduce(vcat, x; init = 1.0))
end

@testset "jax_source: reduce(vcat, cells; init)" begin
    @test_throws "except a vector `init` of `reduce(vcat, cells)`" jax_source(
        joined_number; have = (:x,), want = :total)
    if !rk_jax_available()
        @test_skip false
    else
        u = [0.5, -1.0, 2.0]
        for k in ([1, 2], Int[]), data in ((), (:k, :u))
            agrees(joined_cells, (:s, :k, :u), :total, (1.5, k, u); data,
                   grad = 2 * 1.5 * sum(abs2, k) * sum(abs2, u))
        end
        for x in ([[1.0, 2.0], Float64[], [3.0]], [Float64[]], Vector{Float64}[]), first_entries in (Float64[], [7.0, 8.0])
            entries = [zero(first_entries); reduce(vcat, x; init = Float64[])]
            slope = sum(entries .* (1:length(entries)))
            for options in ((;), (; plate_layout = :chains))
                agrees(joined_rows, (:s, :x, :first_entries), :total, (1.5, x, first_entries);
                       grad = slope, data = (:x, :first_entries), options...)
            end
        end
    end
end

end
