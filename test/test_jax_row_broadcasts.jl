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
@kernel beside_tuple(x::Float64, rows::Vector{Flat}) = begin
    total = sum(weighted.(rows, (1.0, x), x))
end
@kernel beside_masked(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    total = sum(weighted.(rows[[x * i > 1.0 for i in 1:length(rows)]], w, x))
end
@kernel both_masked(x::Float64, rows::Vector{Flat}, w::Vector{Float64}) = begin
    keep = [x * i > 1.0 for i in 1:length(rows)]
    total = sum(weighted.(rows[keep], w[keep], x))
end
@traceable first_of(r, t) = t * r.a
@kernel listed(x::Float64, rows::Vector{Deep}) = begin
    total = sum(first_of.(rows, x))
end

@testset "jax_source: dotted calls over records that have no translation" begin
    for layout in (:padded, :groups, :chains)
        refused(message, kernel, names...) = @test_throws message emitted(kernel, NamedTuple{(:x, names...)}(ntuple(_ -> nothing, length(names) + 1)), layout)
        refused("only numbers, `Ref`s and vectors", beside_matrix, :rows, :w)
        refused("only numbers, `Ref`s and vectors", beside_tuple, :rows)
        refused("vectors padded to different lengths", beside_masked, :rows, :w)
        refused("vectors padded to different lengths", both_masked, :rows, :w)
        refused("are not stored by columns", listed, :rows)
    end
end
end
