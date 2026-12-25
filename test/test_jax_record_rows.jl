module JaxRecordRowsTests
# A vector of named tuples in the data of a `jax_source` module (snag
# `prepare-data-nam-2596c80a`). A caller gives `prepare_data` its rows, dicts by field
# name or tuples in field order. Host code holds every such vector as its rows: raw
# data, the records of a plate and the outputs of a named scan alike. It read some of
# them as columns, so `rows[i].a` gave a field of another row. The functions take the
# columns. The parity checks need `RK_JAX_PYTHON` (`jax_python.jl`).
using ReactiveKernels, Test
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

const Row = @NamedTuple{a::Int, b::Float64}
const Series = @NamedTuple{t::Vector{Float64}, y::Float64}
const Level = @NamedTuple{name::String, inner::Row}

# Rows that the functions read.
@kernel mapped(x::Float64, rows::Vector{Row}) = begin
    parts = plate(rows, Ref(x)) do r, t
        t * r.a + r.b
    end
    total = sum(parts)
    return total
end
@kernel indexed(x::Float64, rows::Vector{Row}) = begin
    parts = plate(eachindex(rows), Ref(rows), Ref(x)) do i, rs, t
        t * rs[i].a + rs[i].b
    end
    total = sum(parts)
    return total
end
@kernel series(x::Float64, rows::Vector{Series}) = begin
    parts = plate(rows, Ref(x)) do r, t
        t * sum(r.t) + r.y
    end
    total = sum(parts)
    return total
end

# Rows that `prepare_data` reads: a helper that grows a list has no other translation.
@traceable function by_index(rows)
    out = Float64[]
    for i in eachindex(rows)
        push!(out, rows[i].a * 10 + rows[i].b)
    end
    out
end
@traceable function by_row(rows)
    out = Float64[]
    for (i, r) in enumerate(rows)
        push!(out, i * r.a + r.b)
    end
    out
end
@traceable function ends(rows)
    out = Float64[]
    isempty(rows) && return out
    push!(out, first(rows).b)
    push!(out, last(rows).b + length(rows))
    push!(out, rows[end].a)
    out
end
row_value(r) = r.a - r.b
@traceable function selected(rows)
    out = Float64[]
    for r in rows[2:end]
        push!(out, r.b)
    end
    for v in row_value.(rows)
        push!(out, v)
    end
    out
end
@traceable function named_levels(rows)
    out = Float64[]
    for i in eachindex(rows)
        push!(out, rows[i].name == "u" ? rows[i].inner.b : -Float64(rows[i].inner.a))
    end
    out
end
for (kernel, helper, T) in ((:host_index, :by_index, :Row), (:host_row, :by_row, :Row), (:host_ends, :ends, :Row),
                            (:host_selected, :selected, :Row), (:host_levels, :named_levels, :Level))
    @eval @kernel $kernel(x::Float64, rows::Vector{$T}) = begin
        v = $helper(rows)
        total = x * sum(v)
        return total
    end
end
# Rows that both read.
@kernel both(x::Float64, rows::Vector{Row}) = begin
    v = by_index(rows)
    parts = plate(rows, v, Ref(x)) do r, w, t
        t * r.a + r.b * w
    end
    total = sum(parts)
    return total
end

# Records that `prepare_data` computes, in a plate and in a scan.
@traceable function record(y)
    out = Float64[]
    push!(out, 2 * y)
    (; a = Int(round(y)), b = out[1])
end
@kernel plate_records(x::Float64, ys::Vector{Float64}) = begin
    rows = plate(ys) do y
        record(y)
    end
    v = by_index(rows)
    total = x * sum(v)
    return total
end
for (kernel, helper) in ((:scan_index, :by_index), (:scan_row, :by_row))
    @eval @kernel $kernel(x::Float64, ys::Vector{Float64}) = begin
        rows = scan(ys; init = 0.0) do carry, y
            next = carry + record(y).b
            (next, (a = next + 1.0, b = y - next))
        end
        v = $helper(rows)
        cells = plate(rows, Ref(x)) do r, t
            t * r.a + r.b
        end
        total = x * sum(v) + sum(cells)
        return total
    end
end

@testset "jax_source: a vector of named tuples in the data" begin
    rows(n) = Row[(a = 2k - 1, b = 2.0^k) for k in 1:n]
    datasets = (rows(2), rows(5), rows(0))
    timed = Series[(t = [1.0, 2.0, 3.0], y = 0.5), (t = [4.0], y = 1.5), (t = Float64[], y = 2.0)]
    levels = Level[(name = "u", inner = (a = 1, b = 2.5)), (name = "w", inner = (a = 3, b = 4.0))]
    ys = ([1.0, 3.0], [1.0, 3.0, 4.0, 2.0])
    cases = Any[]
    spec(name) = getfield(@__MODULE__, name)
    add!(name, input, data; kw...) = push!(cases, (; name, input, data,
        src = jax_source(spec(name); have = (:x, input), want = :total, data = (input,), kw...)))
    for data in datasets
        for name in (:mapped, :indexed, :host_index, :host_row, :host_ends, :host_selected, :both)
            isempty(data) && name === :host_selected && continue  # `rows[2:end]` of no rows
            add!(name, :rows, data)
        end
        for name in (:mapped, :indexed, :both)
            add!(name, :rows, data; plate_layout = :chains)
        end
    end
    add!(:series, :rows, timed)
    add!(:series, :rows, timed; plate_layout = :chains)
    add!(:host_levels, :rows, levels)
    for data in ys, name in (:plate_records, :scan_index, :scan_row)
        add!(name, :ys, data)
    end
    # The functions take one array per field.
    @test occursin("return PreparedData({\"rows\": _rk_columns_np(rows, (np.int64, np.float64, ))})", cases[1].src.text)
    if rk_jax_available()
        got = rk_jax_evaluate_cases([(; c.src, args = (0.7, c.data), grad = true, prepare = true) for c in cases])
        @testset "$(c.name) of $(length(c.data)) rows" for (c, g) in zip(cases, got)
            native = prepare(spec(c.name); have = (:x, c.input), want = :total)
            @test !haskey(g, :error)
            haskey(g, :error) && continue
            @test g.value ≈ native(0.7, c.data) rtol = 1e-12
            # Every total is linear in `x`.
            @test g.grad ≈ native(1.0, c.data) - native(0.0, c.data) rtol = 1e-12 atol = 1e-12
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

@testset "jax_source: the forms a vector of named tuples is given in" begin
    if rk_jax_available()
        mktempdir() do dir
            for (name, kernel) in ((:mapped, mapped), (:host_index, host_index))
                write(joinpath(dir, "$name.py"), jax_source(kernel; have = (:x, :rows), want = :total, data = (:rows,)))
            end
            driver = joinpath(@__DIR__, "jax_record_rows.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end
end
