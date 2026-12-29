module JaxRowBroadcastsTests
# A dotted call over a vector of records in a `jax_source` module, `f.(rows, x)`: `f` of
# each row, beside numbers, `Ref`s and other vectors. The parity checks need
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
const Flat = @NamedTuple{a::Int, b::Float64}
const Nested = @NamedTuple{a::Int, inner::@NamedTuple{p::Float64, q::Float64}}
const Tuples = Tuple{Tuple{Float64,Int},Float64}
const Timed = @NamedTuple{t::Vector{Float64}, y::Float64}
const Deep = @NamedTuple{a::Int, inner::@NamedTuple{p::Vector{Float64}, q::Float64}}

const KINDS = (; flat = (Flat, k -> (a = 2k - 1, b = 2.0^k)), obs = (Obs, k -> Obs(2k - 1, 2.0^k)),
    visit = (Visit, k -> Visit(k, Span(0.5k, 2.0^k))),
    nested = (Nested, k -> (a = k, inner = (p = 0.5k, q = 2.0^k))),
    tuples = (Tuples, k -> ((0.5k, k), 2.0^k)),
    timed = (Timed, k -> (t = collect(1.0:k), y = 2.0^k)))
table(kind, n) = KINDS[kind][1][KINDS[kind][2](k) for k in 1:n]

@traceable value_flat(r, t) = t * r.a + r.b
@traceable value_obs(r, t) = t * r.a + r.b
@traceable value_visit(r, t) = t * r.a + r.inner.p * r.inner.q
@traceable value_nested(r, t) = t * r.a + r.inner.p * r.inner.q
@traceable value_tuples(r, t) = t * r[1][2] + r[1][1] * r[2]
@traceable value_timed(r, t) = t * sum(r.t) + r.y
@traceable weighted(r, w, t) = t * w * r.a + r.b
@traceable shifted(r, v) = r.a * v[1] + r.b * v[2]
@traceable product_of(r, s) = r.a * s.b
@traceable timed_beside(r, s, t) = t * sum(r.t) + s.b
@traceable scaled(t, r) = (a = t * r.a, c = r.b)

for (kind, (T, _)) in pairs(KINDS)
    @eval @kernel $(Symbol(:rows_, kind))(x::Float64, rows::Vector{$T}) = begin
        total = sum($(Symbol(:value_, kind)).(rows, x))
    end
end
# Other operands. A vector of one entry repeats, and so does a single row.
@kernel beside_data(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    total = sum(weighted.(rows, w, x))
end
@kernel beside_input(x::Vector{Float64}, rows::Vector{Flat}) = begin
    total = sum(value_flat.(rows, x))
end
@kernel beside_range(x::Float64, rows::Vector{Flat}) = begin
    total = sum(weighted.(rows, 1:length(rows), x))
end
@kernel beside_ref(x::Vector{Float64}, rows::Vector{Flat}) = begin
    total = sum(shifted.(rows, Ref(x)))
end
@kernel beside_rows(x::Float64, rows::Vector{Flat}, more::Vector{Obs}) = begin
    total = x * sum(product_of.(rows, more))
end
@kernel own_lengths(x::Float64, rows::Vector{Timed}, more::Vector{Flat}) = begin
    total = sum(timed_beside.(rows, more, x))
end
# The fields of a tuple are the entries of a vector.
@kernel beside_tuple(x::Float64, rows::Vector{Flat}) = begin
    total = sum(weighted.(rows, (1.0, x), x))
end
# Within a longer dotted expression, and other functions of a row.
@kernel fused(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    total = sum(2 .* w .* value_flat.(rows, x) .+ x)
end
@kernel anonymous(x::Float64, rows::Vector{Flat}) = begin
    total = sum((r -> r.a * x + r.b).(rows))
end
@kernel fields(x::Float64, rows::Vector{Flat}) = begin
    total = x * sum(getfield.(rows, :b))
end
@kernel named_fields(x::Float64, rows::Vector{Flat}) = begin
    total = x * sum(getindex.(rows, :b))
end
@kernel properties(x::Float64, rows::Vector{Obs}) = begin
    total = x * sum(getproperty.(rows, :b))
end
@kernel lasts(x::Float64, rows::Vector{Tuples}) = begin
    total = x * sum(last.(rows))
end
# The result is a vector of records.
@kernel records(x::Float64, rows::Vector{Flat}) = begin
    made = scaled.(x, rows)
    total = sum(r.a * r.c for r in made; init = 0.0) + length(made)
end
# Some of the rows, and all of them in each cell of a plate.
@kernel masked(x::Float64, rows::Vector{Flat}) = begin
    total = sum(value_flat.(rows[[x * i > 1.0 for i in 1:length(rows)]], x))
end
@kernel masked_map(x::Float64, rows::Vector{Flat}) = begin
    total = sum(map(r -> value_flat(r, x), rows[[x * i > 1.0 for i in 1:length(rows)]]))
end
@kernel sliced(x::Float64, rows::Vector{Flat}) = begin
    total = sum(value_flat.(rows[2:end], x))
end
@kernel in_plate(x::Vector{Float64}, rows::Vector{Flat}) = begin
    parts = plate(x, Ref(rows)) do t, rs
        sum(value_flat.(rs, t))
    end
    total = sum(parts)
end

# Vectors selected by masks beside each other: by the same one, by two that select
# different numbers of entries, and one beside a whole vector. A broadcast repeats a single
# entry and raises where other numbers differ; `map` stops at the shorter vector.
@traceable timed_weight(r, w, t) = t * w * sum(r.t) + r.y
@traceable row_weight(v, w, t) = t * w * sum(v)
@traceable scaled_by(r, w, t) = (a = t * w * r.a, c = r.b)
@kernel beside_masked(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    total = sum(weighted.(rows[[x * i > 1.0 for i in 1:length(rows)]], w, x))
end
@kernel both_masked(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    keep = [x * i > 1.0 for i in 1:length(rows)]
    total = sum(weighted.(rows[keep], w[keep], x))
end
@kernel two_masks(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    keep = [x * i > 1.0 for i in 1:length(rows)]
    other = [v < 1.2 for v in w]
    total = sum(weighted.(rows[keep], w[other], x))
end
@kernel mapped_masks(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    keep = [x * i > 1.0 for i in 1:length(rows)]
    other = [v < 1.2 for v in w]
    total = sum(map((r, v) -> weighted(r, v, x), rows[keep], w[other]))
end
@kernel mapped_mask(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    keep = [x * i > 1.0 for i in 1:length(rows)]
    total = sum(map((r, v) -> weighted(r, v, x), rows[keep], w[keep]))
end
@kernel mapped_numbers(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    total = sum(map((a, b) -> x * a * b, v[[x * a > 1.0 for a in v]], w[[b < 1.2 for b in w]]))
end
@kernel holding_masked(x::Float64, rows::Vector{Timed}, w::Vector{Float64}) = begin
    keep = [x * i > 1.0 for i in 1:length(rows)]
    total = sum(timed_weight.(rows[keep], w[keep], x))
end
@kernel vectors_masked(x::Float64, v::Vector{Vector{Float64}}, w::Vector{Float64}) = begin
    ids = collect(1:length(v))
    total = sum(map((a, b) -> row_weight(a, b, x), v[ids[[x * i > 1.0 for i in ids]]], w[ids[[x * i > 1.0 for i in ids]]]))
end
@kernel vectors_beside_masked(x::Float64, v::Vector{Vector{Float64}}, w::Vector{Float64}) = begin
    total = sum(map((a, b) -> row_weight(a, b, x), v, w[[x * i > 1.0 for i in 1:length(w)]]))
end
@kernel masked_records(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    keep = [x * i > 1.0 for i in 1:length(rows)]
    made = scaled_by.(rows[keep], w[keep], x)
    total = sum(r.a * r.c for r in made; init = 0.0) + length(made)
end
@kernel masked_in_plate(x::Vector{Float64}, rows::Vector{Flat}, w::Vector{Float64}) = begin
    parts = plate(x, Ref(rows), Ref(w)) do t, rs, ws
        keep = [t * i > 1.0 for i in 1:length(rs)]
        sum(weighted.(rs[keep], ws[keep], t))
    end
    total = sum(parts)
end

# What Julia does not reach is not evaluated: an entry past the end of the shorter vector, and
# any entry where masks select none. The function has no value or no derivative there.
@kernel unreached_log(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    total = sum(map((a, b) -> x * b * log(a), v[[x * i > 0.0 for i in 1:length(v)]], w[[x * b > 0.0 for b in w]]))
end
@kernel unreached_root(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    total = sum(map((a, b) -> b * sqrt(x * a), v[[x * i > 0.0 for i in 1:length(v)]], w[[x * b > 0.0 for b in w]]))
end
@kernel unreached_whole(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    total = sum(map((a, b) -> b * sqrt(x * a), v, w[[x * b > 0.0 for b in w]]))
end
@kernel none_selected(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    total = x + sum(map((a, b) -> x * b * log(a), v[[x * i > 9.0 for i in 1:length(v)]], w[[x * i > 8.0 for i in 1:length(w)]]))
end
@kernel none_root(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    total = x + sum(map((a, b) -> b * sqrt(x * a), v[[x * i > 9.0 for i in 1:length(v)]], w[[x * i > 8.0 for i in 1:length(w)]]))
end
@kernel none_in_plate(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    parts = plate(w, Ref(v), Ref(w)) do t, a, b
        sum(map((p, q) -> q * sqrt(x * p), a[[t * i > 1.0 for i in 1:length(a)]], b[[t * i > 0.9 for i in 1:length(b)]]))
    end
    total = sum(parts)
end
# One vector of which nothing is selected: the function runs for no entry either.
@traceable rooted(a, x) = sqrt(x * a)
@kernel none_mapped(x::Float64, t::Float64, v::Vector{Float64}) = begin
    total = sum(map(a -> sqrt(x * a), v[[t * i > 1.0 for i in 1:length(v)]]))
end
@kernel none_logs(x::Float64, t::Float64, v::Vector{Float64}) = begin
    total = sum(map(a -> x * log(a), v[[t * i > 1.0 for i in 1:length(v)]]))
end
@kernel none_listed(x::Float64, t::Float64, v::Vector{Float64}) = begin
    kept = v[[t * i > 1.0 for i in 1:length(v)]]
    total = sum([sqrt(x * a) for a in kept]) + sum((x * log(a) for a in kept); init = 0.0)
end
@kernel none_dotted(x::Float64, t::Float64, v::Vector{Float64}) = begin
    kept = v[[t * i > 1.0 for i in 1:length(v)]]
    total = sum(sqrt.(x .* kept)) + sum(rooted.(kept, x)) + sum(x .* log.(kept))
end
@kernel none_cells(x::Float64, v::Vector{Float64}, w::Vector{Float64}) = begin
    z = plate(w, Ref(v)) do t, a
        kept = a[[t * i > 1.0 for i in 1:length(a)]]
        sum(map(p -> sqrt(x * p), kept)) + sum(sqrt.(x .* kept))
    end
    total = sum(z)
end
@kernel none_ragged(x::Float64, b::Vector{Vector{Float64}}) = begin
    z = plate(b) do y; sum(map(p -> sqrt(x * p), y)) + sum(x .* log.(y)) + sum([x * log(p) for p in y]); end
    total = sum(z)
end
# Whole integers and a range beside selected rows, and whole rows that hold vectors.
@kernel beside_integers(x::Float64, rows::Vector{Flat}, k::Vector{Int}) = begin
    total = sum(weighted.(rows[[x * i > 0.0 for i in 1:length(rows)]], k, x))
end
@kernel beside_range(x::Float64, rows::Vector{Flat}) = begin
    total = sum(weighted.(rows[[x * i > 0.0 for i in 1:length(rows)]], 1:length(rows), x))
end
@kernel holding_whole(x::Float64, rows::Vector{Timed}, w::Vector{Float64}) = begin
    total = sum(map((r, v) -> x * v * sum(r.t) + r.y, rows, w[[x * i > 0.0 for i in 1:length(w)]]))
end
# Ragged rows of a plate's cells, beside a shared vector and beside other rows.
@kernel mapped_row(x::Float64, b::Vector{Vector{Float64}}, w::Vector{Float64}) = begin
    parts = plate(b, Ref(w)) do y, c; sum(map((p, q) -> x * p * q, y, c)); end
    total = sum(parts)
end
@kernel mapped_rows(x::Float64, b::Vector{Vector{Float64}}, c::Vector{Vector{Float64}}) = begin
    parts = plate(b, c) do y, u; sum(map((p, q) -> q * log(p), y, x .* u)); end
    total = sum(parts)
end

const CASES = Any[(name = "$kind, $n rows", kernel = getfield(@__MODULE__, Symbol(:rows_, kind)),
                   args = (; x = 0.7, rows = table(kind, n))) for kind in keys(KINDS) for n in (0, 1, 2, 5)]
add(kernel, name, args) = push!(CASES, (; name, kernel, args))
for (nrows, n) in ((3, 3), (3, 1), (1, 3), (1, 1), (0, 0), (0, 1), (1, 0), (3, 2))
    w, rows = [0.5k for k in 1:n], table(:flat, nrows)
    add(beside_data, "$nrows rows beside $n numbers", (; x = 0.7, rows, w))
    add(beside_input, "$nrows rows beside an input of $n numbers", (; x = w, rows))
    add(fused, "$nrows rows beside $n numbers, fused", (; x = 0.7, rows, w))
    add(beside_rows, "$nrows rows beside $n others", (; x = 0.7, rows, more = table(:obs, n)))
    add(own_lengths, "$nrows rows that hold vectors beside $n others", (; x = 0.7, rows = table(:timed, nrows), more = table(:flat, n)))
end
for n in (0, 1, 4)
    rows = table(:flat, n)
    for kernel in (:beside_range, :anonymous, :fields, :named_fields, :records, :masked, :masked_map)
        add(getfield(@__MODULE__, kernel), "$kernel, $n rows", (; x = 0.7, rows))
    end
    n == 0 || add(sliced, "sliced, $n rows", (; x = 0.7, rows))
    add(lasts, "lasts, $n rows", (; x = 0.7, rows = table(:tuples, n)))
    add(properties, "properties, $n rows", (; x = 0.7, rows = table(:obs, n)))
    add(beside_ref, "beside_ref, $n rows", (; x = [0.7, 0.2], rows))
    add(in_plate, "in_plate, $n rows", (; x = [0.7, 0.2], rows))
end

for n in (0, 1, 2, 5)
    w, rows = [0.5k for k in 1:n], table(:flat, n)
    for kernel in (:both_masked, :beside_masked, :two_masks, :mapped_masks, :mapped_mask, :masked_records)
        add(getfield(@__MODULE__, kernel), "$kernel, $n rows", (; x = 0.7, rows, w))
    end
    add(mapped_numbers, "mapped_numbers, $n entries", (; x = 0.7, v = [1.0k for k in 1:n], w))
    add(holding_masked, "holding_masked, $n rows", (; x = 0.7, rows = table(:timed, n), w))
    add(vectors_masked, "vectors_masked, $n rows", (; x = 0.7, v = [collect(1.0:k) for k in 1:n], w))
    add(vectors_beside_masked, "vectors_beside_masked, $n rows", (; x = 0.7, v = [collect(1.0:k) for k in 1:n], w))
    add(masked_in_plate, "masked_in_plate, $n rows", (; x = [0.7, 0.3], rows, w))
end
# One row selected beside two and more entries, two beside one, and unequal numbers.
for (x, w) in ((0.26, [0.5, 1.0, 1.5, 2.0, 2.5]), (0.7, [0.5, 1.5, 2.0, 2.5, 3.0]), (0.4, [0.5, 1.0]), (0.4, [0.5, 1.0, 1.1, 1.5]),
               (0.1, [0.5, 1.0]), (0.1, [0.5, 1.5]), (0.26, Float64[]))
    rows = table(:flat, 5)
    for kernel in (:two_masks, :mapped_masks, :beside_masked)
        add(getfield(@__MODULE__, kernel), "$kernel, x = $x beside $(length(w)) numbers", (; x, rows, w))
    end
end

for (name, v, w) in ((:unreached_log, [2.0, -1.0], [3.0, -1.0]), (:unreached_root, [2.0, 0.0], [3.0, -1.0]),
                       (:unreached_whole, [2.0, 0.0], [3.0, -1.0]), (:none_selected, [-2.0, 1.0], [1.0, 1.0]),
                       (:none_root, [0.0, 1.0], [1.0, 1.0]), (:none_in_plate, [0.0, 1.0], [0.1, 0.6]))
    add(getfield(@__MODULE__, name), "$name", (; x = 0.7, v, w))
end
for (name, v) in ((:none_mapped, [0.0, 1.0, 2.0]), (:none_logs, [-1.0, 1.0, 2.0]), (:none_listed, [0.0, 1.0, 2.0]), (:none_dotted, [0.0, 1.0, 2.0])), t in (0.1, 0.4, 0.6)
    add(getfield(@__MODULE__, name), "$name, $(count(i -> t * i > 1.0, 1:3)) selected", (; x = 0.7, t, v))
end
add(none_cells, "none_cells", (; x = 0.7, v = [0.0, 1.0, 2.0], w = [0.1, 0.4, 0.6]))
add(none_ragged, "none_ragged", (; x = 0.7, b = [[1.0, 2.0, 3.0], [2.0], Float64[]]))
add(beside_integers, "beside_integers", (; x = 0.7, rows = table(:flat, 3), k = [2, 3, 4]))
add(beside_range, "beside_range", (; x = 0.7, rows = table(:flat, 3)))
for n in 0:3
    add(beside_tuple, "two fields beside $n rows", (; x = 0.7, rows = table(:flat, n)))
end
add(holding_whole, "holding_whole", (; x = 0.7, rows = table(:timed, 3), w = [0.5, 1.0, 1.5]))
add(mapped_row, "mapped_row", (; x = 0.7, b = [[1.0, 2.0, 3.0], [4.0]], w = [1.0, 2.0, 3.0]))
add(mapped_rows, "mapped_rows, two lengths", (; x = 0.7, b = [[1.0, 2.0], [3.0, -1.0]], c = [[2.0, 5.0, 1.0], [5.0]]))
add(mapped_rows, "mapped_rows, an empty row", (; x = 0.7, b = [[1.0, 2.0], Float64[]], c = [[2.0], [5.0, 6.0]]))

emitted(kernel, args, plate_layout) = jax_source(kernel; have = keys(args), want = :total,
    data = Tuple(k for k in keys(args) if k !== :x), plate_layout)
# The rows of a struct as Python gets them, by their fields.
fields_of(x) = x
fields_of(r::Union{Obs,Span,Visit}) = NamedTuple{fieldnames(typeof(r))}(ntuple(k -> fields_of(getfield(r, k)), fieldcount(typeof(r))))
fields_of(rows::Vector{<:Union{Obs,Visit}}) = map(fields_of, rows)
# The gradient, by differences where an entry of the input is one.
slope(f, x::Number) = first(rk_fd_gradient(v -> f(v[1]), [x]))
slope(f, x) = isempty(x) ? Float64[] : rk_fd_gradient(f, x)

@testset "jax_source: a dotted call over a vector of records" begin
    if rk_jax_available()
        jobs = [(; c..., layout) for c in CASES for layout in (:padded, :groups, :chains)]
        got = rk_jax_evaluate_cases([(; src = emitted(j.kernel, j.args, j.layout), args = Any[map(fields_of, values(j.args))...],
                                        grad = true, prepare = true) for j in jobs])
        @testset "$(j.name), $(j.layout)" for (j, g) in zip(jobs, got)
            f(x) = prepare(j.kernel; have = keys(j.args), want = :total)(x, Base.tail(values(j.args))...)
            x = first(j.args)
            expected = try
                f(x)
            catch e
                e isa DimensionMismatch || rethrow()
                e
            end
            if expected isa Exception
                # Not the module's own check, but no number either.
                @test haskey(g, :error)
            else
                @test haskey(g, :value) && isapprox(g.value, expected; rtol = 1e-12)
                @test haskey(g, :grad) && isapprox(g.grad, slope(f, x); rtol = 1e-5, atol = 1e-6)
            end
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

@kernel beside_matrix(x::Float64, rows::Vector{Flat}, w::Matrix{Float64}) = begin
    total = sum(weighted.(rows, w, x))
end
@traceable first_of(r, t) = t * r.a
@kernel listed(x::Float64, rows::Vector{Deep}) = begin
    total = sum(first_of.(rows, x))
end

@testset "jax_source: dotted calls over records that have no translation" begin
    for layout in (:padded, :groups, :chains)
        refused(message, kernel, names...) = @test_throws message emitted(kernel, NamedTuple{(:x, names...)}(ntuple(_ -> nothing, length(names) + 1)), layout)
        refused("only numbers, `Ref`s and vectors", beside_matrix, :rows, :w)
        refused("are not stored by columns", listed, :rows)
    end
end

# These functions accept scalars too. Applying them to the individual
# numbers can silently change the result, even if all rows fit in a matrix.
@traceable row_squares(x) = begin
    rows = [2 .* x, 3 .* x]
    sum(a -> sum(a)^2, rows)
end
@traceable row_count(x) = count(a -> sum(a) > 10, [2 .* x, 3 .* x])
@traceable row_maxima(x) = sum(maximum.([2 .* x, 3 .* x]))
@traceable paired(x) = sum(((a, b) -> sum(a) * sum(b)).([x], [2 .* x, 3 .* x]))
@traceable unequal(x) = sum(a -> length(a) * sum(a), [x, x[2:end], [3.0, 4.0]])
@traceable matrices(x) = sum(a -> sum(a)^2, [x * x', 2 .* (x * x')])
@traceable different_sizes(x) = sum(a -> length(a) * sum(a), [x * x', x * x[2:end]'])
@traceable one_array(x) = sum(((a, k) -> sum(a)^2 * k).((x,), 1:3))
@traceable piped_rows(x) = begin
    rows = [x[1:2], x[3:4]]
    g(r) = begin r = 2 .* r; r[1] = 5.0; r[1] + r[2] end
    sum(rows .|> g) + rows[1][1]
end
@kernel apply_piped(t::Float64, x::Vector{Float64}) = begin
    s = piped_rows(x)
    total = t * s
    return total
end
const ARRAY_CALLS = (:row_squares, :row_count, :row_maxima, :paired, :unequal, :matrices, :different_sizes, :one_array)
for f in ARRAY_CALLS
    @eval @kernel $(Symbol(:apply_, f))(t::Float64, x::Vector{Float64}) = begin
        s = $f(x)
        total = t * s
        return total
    end
end

@kernel active_rows(t::Float64, b::Vector{Vector{Float64}}) = begin
    values = ((a, u) -> isempty(a) ? zero(u) : log(u * sum(a))).(b, t)
    total = sum(values)
    return total
end

@kernel unequal_log(t::Float64, x::Vector{Float64}) = begin
    rows = [x, x[2:end]]
    total = sum(v -> sum(log.(t .* v)), rows)
    return total
end

@testset "jax_source applies a function to whole arrays" begin
    x = [1.0, 2.0, 3.0, 4.0]
    have = (:t, :x)
    want = :total
    @test prepare(apply_row_squares; have, want)(2.0, x) == 2600
    cases = NamedTuple[]
    for f in ARRAY_CALLS, data in ((), (:x,))
        kernel = getfield(@__MODULE__, Symbol(:apply_, f))
        for v in (f === :row_maxima ? (x,) : (x, Float64[]))
            push!(cases, (; name = "$f, $data, length $(length(v))", kernel,
                           args = (2.0, v), have, want, data, grad = true))
        end
    end
    for data in ((), (:x,))
        push!(cases, (; name = "rebind a piped row, $data", kernel = apply_piped,
                       args = (2.0, x), have, want, data, grad = true))
    end
    # Masking the sum alone would leave a NaN derivative at a padded zero.
    for v in (x, [1.0], Float64[])
        push!(cases, (; name = "log of unequal rows, length $(length(v))", kernel = unequal_log,
                       args = (2.0, v), have, want, data = (), grad = true))
    end
    rk_jax_test_cases(cases)

    # Keep one mapped body as both the number of rows and their sizes grow.
    # The empty row must never take the logarithm or contribute a derivative.
    short = [[1.0], Float64[], [3.0, 4.0]]
    long = [collect(1.0:k) for k in 1:20]
    for plate_layout in (:padded, :groups, :chains)
        source(b) = jax_source(active_rows; have = (:t, :b), want, data = (; b), plate_layout)
        src = source(short)
        @test string(src) == string(source(long))
        @test !occursin("jnp.vectorize(", string(src))
        rk_jax_available() || continue
        rows = (short, long, Vector{Float64}[])
        jobs = [(; src, args = (2.0, b), grad = true, prepare = true) for b in rows]
        native = prepare(active_rows; have = (:t, :b), want)
        for (b, g) in zip(rows, rk_jax_evaluate_cases(jobs))
            @test haskey(g, :value) && g.value ≈ native(2.0, b)
            @test haskey(g, :grad) && g.grad ≈ count(!isempty, b) / 2
        end
    end
end
end
