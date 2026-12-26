module JaxNestedRowsTests
# A vector of immutable structs, or of records that hold records, in the data of a
# `jax_source` module. `prepare_data` splits its rows into one array for each number of a
# record, and the functions read a row at the same position of each. The parity checks need
# `RK_JAX_PYTHON` (`jax_python.jl`).
using ReactiveKernels, Test
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

struct Obs
    a::Int
    b::Float64
end
struct Span
    p::Float64
    q::Float64
end
struct Visit
    a::Int
    inner::Span
end
const Nested = @NamedTuple{a::Int, inner::@NamedTuple{p::Float64, q::Float64}}
const Tuples = Tuple{Tuple{Float64,Int},Float64}
# Three levels, and numbers of other types.
const Mixed = @NamedTuple{flag::Bool, inner::Tuple{Int32,@NamedTuple{u::Float32, v::Float64}}}
# Each field is a record, so that its columns could pass for rows.
const Spans = @NamedTuple{u::Span, v::Span}

obs(k) = Obs(2k - 1, 2.0^k)
visit(k) = Visit(k, Span(0.5k, 2.0^k))
nested(k) = (a = k, inner = (p = 0.5k, q = 2.0^k))
tuples(k) = ((0.5k, k), 2.0^k)
mixed(k) = (flag = isodd(k), inner = (Int32(k), (u = 0.5f0 * k, v = 2.0^k)))
const KINDS = (; obs = Obs, visit = Visit, nested = Nested, tuples = Tuples, mixed = Mixed)

# One number of a row and an input.
@traceable value_obs(r, t) = t * r.a + r.b
@traceable value_visit(r, t) = t * r.a + r.inner.p * r.inner.q
@traceable value_nested(r, t) = t * r.a + r.inner.p * r.inner.q
@traceable value_tuples(r, t) = t * r[1][2] + r[1][1] * r[2]
@traceable value_mixed(r, t) = (r.flag ? t : 1.0) * r.inner[1] + r.inner[2].u * r.inner[2].v

for (kind, T) in pairs(KINDS)
    value = Symbol(:value_, kind)
    name(way) = Symbol(way, :_, kind)
    @eval begin
        @kernel $(name(:mapped))(x::Float64, rows::Vector{$T}) = begin
            parts = plate(rows, Ref(x)) do r, t
                $value(r, t)
            end
            total = sum(parts)
        end
        @kernel $(name(:indexed))(x::Float64, rows::Vector{$T}) = begin
            parts = plate(eachindex(rows), Ref(rows), Ref(x)) do i, rs, t
                $value(rs[i], t)
            end
            total = sum(parts)
        end
        @traceable function $(name(:loops))(x, rows)
            s = 0.0
            for r in rows
                s += $value(r, x)
            end
            for (i, r) in enumerate(rows)
                s = 0.5s + i * $value(r, x)
            end
            s + sum($value(r, x) * w for (r, w) in zip(rows, 1:length(rows)); init = 0.0)
        end
        # Several rows at once: a slice, positions, a mask, and ends that are data.
        @traceable function $(name(:parts))(x, rows)
            s = sum($value(r, x) for r in rows[1:end-1]; init = 0.0)
            s += 3.0 * sum($value(r, x) for r in rows[[x * i > 1.0 for i in 1:length(rows)]]; init = 0.0)
            for r in rows[(x > 0.5 ? 2 : 1):end]
                s += 5.0 * $value(r, x)
            end
            s
        end
        @traceable function $(name(:picked))(x, rows)
            rest = rows[2:end]
            sum(map(r -> $value(r, x), rows[[2, 1, 2]])) + 3.0 * $value(rest[1], x) + length(rest) - $value(last(rows), x)
        end
        # Rows that `prepare_data` reads, and the functions after it.
        @traceable function $(name(:list))(rows)
            out = Float64[]
            for i in eachindex(rows)
                push!(out, $value(rows[i], 1.0) + i)
            end
            out
        end
        @kernel $(name(:both))(x::Float64, rows::Vector{$T}) = begin
            v = $(name(:list))(rows)
            parts = plate(rows, v, Ref(x)) do r, w, t
                $value(r, t) * w
            end
            total = sum(parts)
        end
        @kernel $(name(:read))(x::Float64, rows::Vector{$T}) = begin total = $(name(:loops))(x, rows) end
        @kernel $(name(:some))(x::Float64, rows::Vector{$T}) = begin total = $(name(:parts))(x, rows) end
        @kernel $(name(:pick))(x::Float64, rows::Vector{$T}) = begin total = $(name(:picked))(x, rows) end
    end
end
@kernel spans(x::Float64, rows::Vector{Spans}) = begin
    parts = plate(rows, Ref(x)) do r, t
        t * r.u.p + r.u.q * r.v.p + r.v.q
    end
    total = sum(parts)
end

# Rows with a vector of their own length. A selection of rows used to lose those lengths, so
# that the padding of a shorter row counted as its entries.
const Series = @NamedTuple{t::Vector{Float64}, y::Float64}
struct Timed
    t::Vector{Float64}
    y::Float64
end
const SERIES = (; series = Series, timed = Timed)
series(t, y) = (; t, y)
timed(t, y) = Timed(t, y)
@traceable value_series(r, x) = x * sum(r.t) + r.y + 0.1 * length(r.t)
for (kind, T) in pairs(SERIES)
    name(way) = Symbol(way, :_, kind)
    @eval begin
        @traceable $(name(:slices))(x, rows) =
            sum(value_series(r, x) for r in rows[1:end-1]; init = 0.0) +
            3.0 * sum(map(r -> value_series(r, x), rows[2:end]))
        @traceable $(name(:gathers))(x, rows) = sum(map(r -> value_series(r, x), rows[[3, 1, 4, 1]]))
        @traceable $(name(:masks))(x, rows) =
            sum(value_series(r, x) for r in rows[[x * i > 1.0 for i in 1:length(rows)]]; init = 0.0)
        @traceable function $(name(:ends))(x, rows)
            s = 0.0
            for r in rows[(x > 0.5 ? 2 : 1):end]
                s = 0.5s + value_series(r, x)
            end
            s
        end
        @traceable function $(name(:entries))(x, rows)
            rest = rows[2:end]
            value_series(rest[1], x) + length(rest) - 2.0 * value_series(rest[end], x) + rest[1].t[2]
        end
        @kernel $(name(:slice))(x::Float64, rows::Vector{$T}) = begin total = $(name(:slices))(x, rows) end
        @kernel $(name(:gather))(x::Float64, rows::Vector{$T}) = begin total = $(name(:gathers))(x, rows) end
        @kernel $(name(:mask))(x::Float64, rows::Vector{$T}) = begin total = $(name(:masks))(x, rows) end
        @kernel $(name(:end))(x::Float64, rows::Vector{$T}) = begin total = $(name(:ends))(x, rows) end
        @kernel $(name(:entry))(x::Float64, rows::Vector{$T}) = begin total = $(name(:entries))(x, rows) end
        @kernel $(name(:plated))(x::Float64, rows::Vector{$T}) = begin
            some = rows[2:end]
            parts = plate(some, Ref(x)) do r, t
                value_series(r, t)
            end
            total = sum(parts)
        end
    end
end

# A row as Python gives it: the values of its fields in order.
python(x::Number) = x
python(x::AbstractVector) = map(python, x)
python(x) = ntuple(k -> python(getfield(x, k)), fieldcount(typeof(x)))

@testset "jax_source: rows of structs and of nested records" begin
    cases = Any[]
    for kind in keys(KINDS), way in (:mapped, :indexed, :read, :some, :pick, :both), n in (2, 5, 0),
        layout in (:padded, :chains)
        n == 0 && way === :pick && continue
        # The layouts differ in how a plate's rows and a traced selection are stored.
        layout === :chains && !(n == 5 && way in (:mapped, :indexed, :some)) && continue
        n == 5 || kind in (:obs, :nested) || continue
        spec = getfield(@__MODULE__, Symbol(way, :_, kind))
        rows = KINDS[kind][getfield(@__MODULE__, kind)(k) for k in 1:n]
        push!(cases, (; kind, way, layout, rows, spec,
            src = jax_source(spec; have = (:x, :rows), want = :total, data = (:rows,), plate_layout = layout)))
    end
    if rk_jax_available()
        got = rk_jax_evaluate_cases([(; c.src, args = (0.7, python(c.rows)), grad = true, prepare = true) for c in cases])
        natives = Dict(c.spec => prepare(c.spec; have = (:x, :rows), want = :total) for c in cases)
        @testset "$(c.way), $(length(c.rows)) $(c.kind), $(c.layout)" for (c, g) in zip(cases, got)
            f = natives[c.spec]
            @test !haskey(g, :error)
            haskey(g, :error) && (@info "failed" c.way c.kind g.error; continue)
            @test g.value ≈ f(0.7, c.rows) rtol = 1e-12
            # Near 0.7 every total is linear in `x`.
            @test g.grad ≈ (f(0.71, c.rows) - f(0.69, c.rows)) / 0.02 rtol = 1e-9 atol = 1e-9
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

@testset "jax_source: selected rows keep the lengths of their vectors" begin
    data = (([1.0], 2.0), ([2.0, 3.0, 5.0], 4.0), (Float64[], 8.0), ([7.0, 11.0], 16.0))
    # The mask selects rows 2 to 4, row 4, all rows and none.
    cases = [(; way, kind, layout, x, spec, src, rows = SERIES[kind][getfield(@__MODULE__, kind)(d...) for d in data])
             for way in (:slice, :gather, :mask, :end, :entry, :plated) for kind in keys(SERIES)
             for spec in (getfield(@__MODULE__, Symbol(way, :_, kind)),) for layout in (:padded, :chains)
             for src in (jax_source(spec; have = (:x, :rows), want = :total, data = (:rows,), plate_layout = layout),)
             for x in (way in (:mask, :end) ? (0.7, 0.3, 1.5, 0.2) : (0.7,))]
    if rk_jax_available()
        got = rk_jax_evaluate_cases([(; c.src, args = (c.x, python(c.rows)), grad = true, prepare = true) for c in cases])
        natives = Dict(c.spec => prepare(c.spec; have = (:x, :rows), want = :total) for c in cases)
        @testset "$(c.way), $(c.kind), $(c.layout), x = $(c.x)" for (c, g) in zip(cases, got)
            f = natives[c.spec]
            @test !haskey(g, :error)
            haskey(g, :error) && (@info "failed" c.way c.kind c.layout g.error; continue)
            @test g.value ≈ f(c.x, c.rows) rtol = 1e-12
            @test g.grad ≈ (f(c.x + 1e-3, c.rows) - f(c.x - 1e-3, c.rows)) / 2e-3 rtol = 1e-9 atol = 1e-9
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

# An `if`, a loop or a function hands such rows out. The number of rows is kept beside them,
# and it used to be lost there: the padding counted as rows, another value without an error,
# or `length(r)` was a Python error. It leaves with the rows where it stays the same, and the
# program is refused where a branch or a step gives another one.
above(c) = :(rows[[x * i > $c for i in 1:length(rows)]])
@traceable above_one(x, rows) = rows[[x * i > 1.0 for i in 1:length(rows)]]
@traceable doubled(r) = (a = r.a, inner = (p = 2 * r.inner.p, q = r.inner.q))
@traceable function read_all(r, x)
    s = x * length(r) + 3.0 * r[end].inner.q + 5.0 * sum(map(v -> value_nested(v, x), r))
    s += 7.0 * sum(value_nested(v, x) for v in r; init = 0.0)
    for v in r
        s = 0.5s + value_nested(v, x)
    end
    s
end
const SAME_COUNT = [
    :branch => :(let r = rows; if x > 0.5; r = rows[[4, 3, 2, 1]]; end; read_all(r, x) end),
    :both_arms => :(let; if x > 0.5; r = rows[[4, 3, 2, 1]]; else; r = rows; end; read_all(r, x) end),
    :ternary => :(let r = x > 0.5 ? rows[[4, 3, 2, 1]] : rows; read_all(r, x) end),
    :loop => :(let r = rows; for k in 1:3; r = r[[2, 1, 4, 3]]; end; read_all(r, x) end),
    :selected => :(let r = $(above(0.65)); if x > 0.5; r = map(doubled, r); end; read_all(r, x) end),
    :selected_loop => :(let r = $(above(0.65)); for k in 1:2; r = map(doubled, r); end; read_all(r, x) end),
    :helper => :(let r = above_one(x, rows); read_all(r, x) end),
    :beside => :(let t = ($(above(0.65)), 1.0); if x > 0.5; t = (t[1], 3.0); end; t[2] * read_all(t[1], x) end),
]
const OTHER_COUNT = [
    :branch => :(let r = $(above(0.0)); if x > 0.5; r = $(above(1.0)); end; read_all(r, x) end),
    :from_all => :(let r = rows; if x > 0.5; r = $(above(1.0)); end; read_all(r, x) end),
    :both_arms => :(let; if x > 0.5; r = $(above(1.0)); else; r = $(above(0.5)); end; read_all(r, x) end),
    :ternary => :(let r = x > 0.5 ? $(above(1.0)) : rows; read_all(r, x) end),
    :for => :(let r = $(above(0.0)); for k in 1:2; r = rows[[x * i > k / 2 for i in 1:length(rows)]]; end; read_all(r, x) end),
    :while => :(let r = $(above(0.0)), k = 0; while k < 2; k += 1; r = rows[[x * i > k / 2 for i in 1:length(rows)]]; end; read_all(r, x) end),
    :tuple => :(let t = (1.0, $(above(0.0))); if x > 0.5; t = (2.0, $(above(1.0))); end; t[1] * read_all(t[2], x) end),
]
for (kind, forms) in (:same => SAME_COUNT, :other => OTHER_COUNT), (form, body) in forms
    @eval @kernel $(Symbol(kind, :_count_, form))(x::Float64, rows::Vector{Nested}) = begin
        total = $body
    end
end

@testset "jax_source: nested records that an `if`, a loop or a function hands out" begin
    source(k) = jax_source(k; have = (:x, :rows), want = :total, data = (:rows,))
    @testset "another number of rows: $form" for (form, _) in OTHER_COUNT
        @test_throws "has no JAX translation yet" source(getfield(@__MODULE__, Symbol(:other_count_, form)))
    end
    if rk_jax_available()
        rows = Nested[nested(k) for k in 1:4]
        # The branch is taken and not. The masks select all four rows or three, and two or one.
        cases = [(; form, x, k, src = source(k)) for (form, _) in SAME_COUNT
                 for k in (getfield(@__MODULE__, Symbol(:same_count_, form)),) for x in (0.7, 0.3)]
        got = rk_jax_evaluate_cases([(; c.src, args = (c.x, python(rows)), grad = true, prepare = true) for c in cases])
        @testset "$(c.form), x = $(c.x)" for (c, g) in zip(cases, got)
            f = prepare(c.k; have = (:x, :rows), want = :total)
            @test !haskey(g, :error)
            haskey(g, :error) && (@info "failed" c.form c.x g.error; continue)
            @test g.value ≈ f(c.x, rows) rtol = 1e-12
            # Near these `x` every total is linear in it.
            @test g.grad ≈ (f(c.x + 1e-3, rows) - f(c.x - 1e-3, rows)) / 2e-3 rtol = 1e-9 atol = 1e-9
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

# `map` over selected rows, and a conditional whose arms are such rows. The number of rows was
# taken for lengths inside each row, or a row's vectors lost theirs, which ended in a Python
# error or, where both arms select rows or a row has two vectors, in another value.
const Flat = @NamedTuple{a::Float64, b::Float64}
const Late = @NamedTuple{y::Float64, t::Vector{Float64}}
const Two = @NamedTuple{t::Vector{Float64}, u::Vector{Float64}}
@traceable row_value(r::Flat, x) = x * r.a + r.b
@traceable row_value(r::Union{Series,Late}, x) = x * sum(r.t) + r.y + 0.1 * length(r.t)
@traceable row_value(r::Two, x) = x * sum(r.t) + 3.0 * sum(r.u) + 0.1 * length(r.t) + 0.01 * length(r.u)
@traceable function read_rows(r, x)
    s = x * length(r) + 5.0 * sum(map(v -> row_value(v, x), r)) + 7.0 * sum(row_value(v, x) for v in r; init = 0.0) +
        2.0 * sum(row_value.(r, x))
    for v in r
        s = 0.5s + row_value(v, x)
    end
    s
end
const VECTORS = ([1.0], [2.0, 3.0, 5.0], Float64[], [7.0, 11.0])
const SELECTED_ROWS = (; flat = Flat[(a = 1.0k, b = 2.0^k) for k in 1:4],
    series = Series[(t = VECTORS[k], y = 2.0^k) for k in 1:4], late = Late[(y = 2.0^k, t = VECTORS[k]) for k in 1:4],
    two = Two[(t = VECTORS[k], u = VECTORS[5-k]) for k in 1:4],
    # As many rows as vectors in a row, so that one count can pass for the other.
    pair = Two[(t = VECTORS[k], u = VECTORS[5-k]) for k in 2:3])
const SELECTIONS = [
    (:flat, :mask, above(0.65)),
    (:flat, :mask_or_all, :(x > 0.5 ? $(above(1.0)) : rows)),
    (:flat, :all_or_mask, :(x > 0.5 ? rows : $(above(0.5)))),
    (:flat, :two_masks, :(x > 0.5 ? $(above(1.0)) : $(above(0.5)))),
    (:flat, :none_or_all, :(x > 0.5 ? $(above(3.0)) : rows)),
    # Two rows are stored in one arm, and four in the other.
    (:flat, :mask_or_two, :(x > 0.5 ? $(above(1.0)) : rows[[2, 1]])),
    [(kind, :order_or_all, :(x > 0.5 ? rows[[4, 3, 2, 1]] : rows)) for kind in (:flat, :series, :late, :two)]...,
    (:pair, :order_or_all, :(x > 0.5 ? rows[[2, 1]] : rows)),
]
for (kind, form, body) in SELECTIONS
    @eval @kernel $(Symbol(:selection_, form, :_, kind))(x::Float64, rows::$(typeof(SELECTED_ROWS[kind]))) = begin
        total = let r = $body; read_rows(r, x) end
    end
end

@testset "jax_source: `map` and conditionals over selected rows" begin
    if rk_jax_available()
        cases = [(; kind, form, x, k, src = jax_source(k; have = (:x, :rows), want = :total, data = (:rows,)))
                 for (kind, form, _) in SELECTIONS for k in (getfield(@__MODULE__, Symbol(:selection_, form, :_, kind)),)
                 for x in (0.7, 0.3)]
        got = rk_jax_evaluate_cases([(; c.src, args = (c.x, python(SELECTED_ROWS[c.kind])), grad = true, prepare = true) for c in cases])
        @testset "$(c.form), $(c.kind), x = $(c.x)" for (c, g) in zip(cases, got)
            f, rows = prepare(c.k; have = (:x, :rows), want = :total), SELECTED_ROWS[c.kind]
            @test !haskey(g, :error)
            haskey(g, :error) && (@info "failed" c.form c.kind c.x g.error; continue)
            @test g.value ≈ f(c.x, rows) rtol = 1e-12
            # Near these `x` every total is at most quadratic in it.
            @test g.grad ≈ (f(c.x + 1e-3, rows) - f(c.x - 1e-3, rows)) / 2e-3 rtol = 1e-9 atol = 1e-9
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

# A vector inside a record of the row: `prepare_data` returns the list of such rows.
const Deep = @NamedTuple{a::Int, inner::@NamedTuple{p::Vector{Float64}, q::Float64}}
@traceable deep_value(r, x) = x * r.a + sum(r.inner.p) * r.inner.q
@traceable deep_list(rows) = [deep_value(r, 1.0) for r in rows]
@traceable deep_second(x, rows) = x * rows[2].inner.p[3]
@traceable deep_loop(x, rows) = (s = 0.0; for r in rows; s += deep_value(r, x); end; s)
@kernel deep_fixed(x::Float64, rows::Vector{Deep}) = begin
    total = x * rows[1].inner.q + deep_value(first(rows), x) + deep_second(x, rows)
end
@kernel deep_prepared(x::Float64, rows::Vector{Deep}) = begin
    v = deep_list(rows)
    total = x * sum(v) + rows[1].a
end
@kernel deep_count(x::Float64, rows::Vector{Deep}) = begin total = x * length(rows) end
@kernel deep_last(x::Float64, rows::Vector{Deep}) = begin total = x * rows[end].a end
@kernel deep_looped(x::Float64, rows::Vector{Deep}) = begin total = deep_loop(x, rows) end
@kernel deep_plate(x::Float64, rows::Vector{Deep}) = begin
    parts = plate(rows, Ref(x)) do r, t
        t * r.a
    end
    total = sum(parts)
end
@kernel deep_comprehension(x::Float64, rows::Vector{Deep}) = begin
    total = sum([x * r.a for r in rows])
end

@testset "jax_source: rows with a vector inside a record" begin
    source(k, plate_layout) = jax_source(k; have = (:x, :rows), want = :total, data = (:rows,), plate_layout)
    for k in (deep_count, deep_last, deep_looped, deep_plate, deep_comprehension), layout in (:padded, :groups, :chains)
        @test_throws "input `rows`, a `$(Vector{Deep})`, are not stored by columns" source(k, layout)
    end
    if rk_jax_available()
        rows = Deep[(a = k, inner = (p = collect(1.0:n), q = 2.0^k)) for (k, n) in ((1, 1), (2, 3), (3, 2))]
        listed = [(r.a, (r.inner.p, r.inner.q)) for r in rows]
        cases = [(; k, layout) for k in (deep_fixed, deep_prepared) for layout in (:padded, :groups, :chains)]
        got = rk_jax_evaluate_cases([(; src = source(c.k, c.layout), args = (0.7, listed), grad = true, prepare = true)
                                     for c in cases])
        for (c, g) in zip(cases, got)
            f = prepare(c.k; have = (:x, :rows), want = :total)
            @test g.value ≈ f(0.7, rows) rtol = 1e-12
            @test g.grad ≈ f(1.7, rows) - f(0.7, rows) rtol = 1e-10
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

@testset "jax_source: the forms such rows are given in" begin
    if rk_jax_available()
        mktempdir() do dir
            for kernel in (:mapped_obs, :mapped_nested, :mapped_visit, :spans, :both_visit)
                write(joinpath(dir, "$kernel.py"),
                      jax_source(getfield(@__MODULE__, kernel); have = (:x, :rows), want = :total, data = (:rows,)))
            end
            driver = joinpath(@__DIR__, "jax_nested_rows.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end
end
