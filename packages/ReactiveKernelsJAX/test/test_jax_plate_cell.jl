module JAXPlateCellTests
using ReactiveKernels, Test
include("jax_python.jl")
include("../../ReactiveKernels/test/array_cell_cases.jl")

@kernel function additive(x::Vector{Float64}, y::Vector{Float64})
    entries = plate(x, y) do a, b
        a + b
    end
    return entries
end

@kernel function indexed(x::Vector{Float64}, group::Vector{Int})
    values = x[group]
    entries = plate(values) do a
        a > 0 ? log(a) : -a
    end
    return entries
end

@kernel function grid(x::Matrix{Float64}, y::Vector{Float64})
    entries = plate(x, y) do a, b
        a - b
    end
    return entries
end

@kernel function captured(x::Vector{Float64}, group::Vector{Int})
    squares = x .* x
    entries = plate(group, Ref(squares)) do i, table
        table[i]
    end
    return entries
end

@kernel function packed(x::Vector{Float64}, group::Vector{Int}, stop::Int)
    block::AbstractVector{Float64} = view(x, 2:stop)
    a = x[1]
    entries = plate(a, block[group]) do intercept, offset
        intercept + offset
    end
    return entries
end

@kernel function chained(x::Vector{Float64}, rows::Vector{Vector{Int}})
    parts = plate(rows, Ref(x)) do ids, table
        sum(table[ids])
    end
    entries = plate(parts) do a
        [a, a * a]
    end
    return entries
end

@kernel function cumulative(x::Vector{Float64})
    prefix::Vector{Float64} = cumsum(x)
    entries = plate(prefix) do a
        2a
    end
    return entries
end

select(spec) = plate_cell(spec, :entries; index = :row, name = :selected, locality = :error)

@testset "JAX selects a single plate cell at a runtime position" begin
    have = (:x, :y, :row)
    want = :selected
    types = (x = Vector{Float64}, y = Vector{Float64}, row = Int)
    x = [0.25, -0.75, 4., 5.]
    y = [1.5, 0.25, 0.25, 0.25]
    cell = select(additive)
    native = prepare(cell; have, want)
    @test [native(x, y, i) for i in eachindex(x)] == x + y
    @test native(x, [2.], 3) == 6.
    @test_throws BoundsError native(x, y, 0)
    bound = jax_source(cell; have, want, types, data = (; y))
    @test string(bound) == string(jax_source(cell; have, want, types, data = (y = ones(21),)))
    direct = jax_source(cell; have, want, types)
    @test_throws JAXEmissionError jax_source(cell; have, want, types = (row = Float64,))
    matrix = jax_source(select(grid); have, want, types = (row = Int,))
    @test prepare(select(grid); have, want)([1. 3.; 2. 4.], [1., 5.], 3) == 2.

    # A bad gather outside the selected row must never run.
    picked = select(indexed)
    positions = [3, 2, 20]
    read = prepare(picked; have = (:x, :group, :row), want)
    @test read(x, positions, 1) == log(4.)
    @test read(x, positions, 2) == 0.75
    gather = jax_source(picked; have = (:x, :group, :row), want,
                        types = (row = Int,), data = (:group,))
    both = jax_source(picked; have = (:x, :group, :row), types = (row = Int,),
                      functions = (one = :selected, full = :entries))
    prepared = jax_source(picked; have = (:x, :group, :row), want,
                          types = (row = Int,), data = (:x, :group))
    capture = jax_source(select(captured); have = (:x, :group, :row), want,
                         types = (row = Int,), data = (:group,))
    block = jax_source(select(packed); have = (:x, :group, :stop, :row), want,
                       types = (row = Int,), data = (:group, :stop))
    rows = [Int[], [2, 2, 1], [20]]
    vector_cell = select(chained)
    pair = prepare(vector_cell; have = (:x, :rows, :row), want)
    @test pair(x, rows, 1) == [0., 0.]
    @test pair(x, rows, 2) == [-1.25, 1.5625]
    chain = jax_source(vector_cell; have = (:x, :rows, :row), want,
                       types = (row = Int,), data = (:rows,))

    # As in native preparation, locality=:error must name a whole producer
    # that the cell reads only at rows (plate_cell's locality contract).
    @test_throws PartitionLocalityError jax_source(select(cumulative);
        have = (:x, :row), want, types = (row = Int,))
    if rk_jax_available()
        mktempdir() do dir
            for (name, src) in pairs((; direct, bound, matrix, both, gather, prepared, capture, block, chain))
                write(joinpath(dir, string(name, ".py")), src)
            end
            driver = joinpath(@__DIR__, "jax_plate_cell.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

# A producer's body may also be one call of a function.
called(a, t) = a * t
@testset "JAX cells read through a producer of one call" begin
    kernel = kernel_from_expr(:(plain_call(x::Vector{Float64}, s::Float64, picks::Vector{Int}) = begin
        values = plate(x, Ref(s)) do a, t
            called(a, t)
        end
        entries = plate(picks) do p
            exp(values[p])
        end
        return entries
    end); mod = @__MODULE__)
    spec = plate_cell(kernel, :entries; index = :row, name = :selected)
    @test occursin("exp", string(jax_source(spec; have = (:x, :s, :picks, :row), want = :selected, types = (; row = Int))))
end

@testset "JAX reads one row of a dotted call over array cells" begin
    calls = collect(ARRAY_CELL_CALLS)
    sources = [jax_source(array_cell_selection(call); have = (:x, :y, :g, :row), want = :selected, types = (; row = Int))
               for call in calls]
    if rk_jax_available()
        x, others... = ARRAY_CELL_INPUTS
        cases = [(; src, args = (x, others..., row), grad = true, prepare = false) for src in sources for row in 1:4]
        results = reshape(rk_jax_evaluate_cases(cases), 4, :)
        @testset "$name" for (k, name) in enumerate(keys(ARRAY_CELL_CALLS))
            @test [r.value for r in results[:, k]] ≈ array_cell_entries(calls[k])
            entries, h = prepare(array_cell_kernel(calls[k])), 1e-6
            for row in 1:4
                at(d) = entries(x .+ d, others...)[row]
                @test results[row, k].grad ≈ [(at(h .* (1:4 .== i)) - at(-h .* (1:4 .== i))) / 2h for i in 1:4] atol = 1e-7
            end
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

# Native cells read such an array only at the positions that the function gives.
# JAX reads the whole array, whatever the index is, and gives the same values.
place(a, r, j) = a[2 * (r - 1) + j]
@testset "JAX cells find their indices with a function" begin
    have, want, types = (:x, :a, :rows, :picks, :row), :selected, (; row = Int)
    x, a, rows, picks = [0.1, 0.2, 0.3, 0.4], [2, 3, 1, 2], [1, 2], [2, 1]
    modules, expected = [], Any[]
    for cell in (:(sum(field[place(a, r, j)] for j in 1:2; init = 0.0)),
                 :(sum(field[end - place(a, r, j)] for j in 1:2; init = 0.0)),
                 :(sum(field[length(field) - place(a, r, j)] for j in 1:2; init = 0.0)),
                 :(sum(sum(field[[place(a, r, j), 1]]) for j in 1:2; init = 0.0))),
        bindings in ((;), (; place)), locality in (:ignore, :error)

        source = :(found_index(x::Vector{Float64}, a::Vector{Int}, rows::Vector{Int}, picks::Vector{Int}) = begin
            field = x[1:4]
            values = plate(rows) do r
                $cell
            end
            entries = plate(picks) do p
                exp(values[p])
            end
            return entries
        end)
        kernel = kernel_from_expr(source; mod = @__MODULE__, bindings)
        spec = plate_cell(kernel, :entries; index = :row, name = :selected, locality)
        native = prepare(spec; have, want, bound = (; a, rows, picks))
        @test length(partition_footprint(native, x, 1).x) < 4
        push!(modules, jax_source(spec; have, want, types))
        append!(expected, [native(x, row) for row in 1:2])
    end
    # An array without a row form is still refused by name, as in native preparation.
    whole = kernel_from_expr(:(found_whole(x::Vector{Float64}, a::Vector{Int}, rows::Vector{Int}, picks::Vector{Int}) = begin
        field = cumsum(x)
        values = plate(rows) do r
            sum(field[place(a, r, j)] for j in 1:2; init = 0.0)
        end
        entries = plate(picks) do p
            exp(values[p])
        end
        return entries
    end); mod = @__MODULE__)
    @test_throws PartitionLocalityError jax_source(
        plate_cell(whole, :entries; index = :row, name = :selected, locality = :error); have, want, types)
    if rk_jax_available()
        mktempdir() do dir
            foreach(k -> write(joinpath(dir, "cell$k.py"), modules[k]), eachindex(modules))
            driver = joinpath(@__DIR__, "jax_cell_indices.py")
            @test rk_jax_passes(`$driver $dir $(join(expected, ","))`)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
end
