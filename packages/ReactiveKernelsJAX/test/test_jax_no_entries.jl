module JAXNoEntriesTests
# A vector can have storage and no entry: an empty row of ragged data, or a selection of
# none. A function then runs for none of its numbers, so the value and the slope are
# Julia's, whatever the storage holds, and no check of the function fails.
using ReactiveKernels, Test
include("jax_python.jl")

const V, Rows = Vector{Float64}, Vector{Vector{Float64}}
const Timed = @NamedTuple{t::Vector{Float64}, y::Float64}
@traceable rooted(a, x) = sqrt(x * a)
@traceable row_total(r, x) = sum(sqrt.(x .* r.t)) * r.y

# Functions with a check of their own, in the body of another map.
@kernel nested(x::Float64, b::Rows) = begin
    z = plate(b) do y
        sum(map(p -> sum(log.(1.0 .+ x .* p .* y)), y)) + sum([sum(sqrt.(p .* y .* x)) for p in y]) +
            sum([sum(rooted.(p .* y, x)) for p in y])
    end
    total = sum(z)
end
@kernel under_a_branch(x::Float64, b::Rows) = begin
    z = plate(b) do y; minimum(vcat(y, 1.0)) > 0.0 ? sum(sqrt.(x .* y)) : x; end
    total = sum(z)
end
@kernel failing(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum([sum(sqrt.(p .* x .* y)) for p in y]); end
    total = sum(z)
end
@kernel of_records(x::Float64, t::Float64, rs::Vector{Timed}) = begin
    kept = rs[[x * t * i > 1.0 for i in 1:length(rs)]]
    total = sum(map(r -> row_total(r, x), kept)) + sum([row_total(r, x) for r in kept])
end
# Rows whose first entry is missing.
@kernel masked_rows(x::Float64, b::Rows) = begin
    z = plate(b) do y
        good = y[.!isnan.(y)]
        sum(x .* good) + sum((x .* good .- 1.0) .^ 2) + sum(x * good) + sum(good / x) + sum(good + x * good)
    end
    total = sum(z)
end
# Selections that the parameter decides, so that the module selects them.
@kernel arithmetic(x::Float64, t::Float64, v::V) = begin
    kept = v[[x * t * i > 1.0 for i in 1:length(v)]]
    total = x + sum(x .* kept) + sum(kept .+ x) + sum(kept .- x) + sum(x * kept)
end
@kernel selected_in_cells(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(sqrt.(x .* y[x .* y .> 1.05])) + sum(map(p -> log(p) * x, y[x .* y .> 1.75])); end
    total = sum(z)
end
@kernel roots(x::Float64, t::Float64, v::V) = begin
    kept = v[[x * t * i > 1.0 for i in 1:length(v)]]
    total = x + sum(sqrt.(x .* kept)) + sum(rooted.(kept, x)) + sum(map(a -> log(a) * x, kept))
end
# `w[1]` and `y[end]` are read for an entry only.
@kernel unread(x::Float64, t::Float64, v::V, w::V) = begin
    kept = v[[x * t * i > 1.0 for i in 1:length(v)]]
    total = x + sum([w[1] * a * x for a in kept]) + sum(map(a -> w[1] * a * x, kept)) + sum((a -> w[1] * a * x).(kept))
end
# The same where the data alone select, so that the vector itself is empty.
@kernel unread_fixed(x::Float64, t::Float64, v::V, w::V) = begin
    kept = v[[t * i > 1.0 for i in 1:length(v)]]
    total = x + sum([w[1] * a * x for a in kept]) + sum(map(a -> w[1] * a * x, kept)) + sum((a -> w[1] * a * x).(kept))
end
@kernel unread_end(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(map(p -> x * p / y[end], y)) + sum([x * p / y[end] for p in y]); end
    total = sum(z)
end

const CASES = NamedTuple[]
add(kernel, name, args) = push!(CASES, (; kernel, name, args = (; x = 0.7, args...)))
full, gaps, none = [[1.0, 2.0, 3.0], [2.0]], [[1.0, 2.0, 3.0], [2.0], Float64[]], [Float64[], Float64[]]
for (n, b) in (("full rows", full), ("an empty row", gaps), ("no entry", none))
    add(nested, "nested, $n", (; b)); add(selected_in_cells, "selected_in_cells, $n", (; b)); add(unread_end, "unread_end, $n", (; b))
end
add(under_a_branch, "under_a_branch", (; b = [[1.0, 2.0], [-1.0, 1.0, 2.0], [3.0]]))
add(failing, "failing", (; b = [[1.0, 2.0], [-1.0, 1.0, 2.0]]))
let rs = Timed[(; t = [1.0, 2.0], y = 0.5), (; t = [3.0], y = 1.5), (; t = [1.0], y = 2.0)]
    add(of_records, "of_records, none", (; t = 0.1, rs)); add(of_records, "of_records, one", (; t = 0.5, rs))
end
add(masked_rows, "masked_rows", (; b = [[NaN, NaN], [1.0, NaN], [NaN]]))
for (kernel, name) in ((arithmetic, "arithmetic"), (roots, "roots"))
    for v in ([0.0, 1.0, 2.0], [-1.0, 1.0, 2.0], [NaN, 1.0, 2.0], [Inf, 1.0, 2.0])
        add(kernel, "$name, none of $v", (; t = 0.1, v))
    end
    add(kernel, "$name, two", (; t = 0.8, v = [0.0, 1.0, 2.0]))
end
add(unread, "unread, none", (; t = 0.1, v = [0.5, 1.0, 2.0], w = Float64[]))
add(unread, "unread, one", (; t = 0.5, v = [0.5, 1.0, 2.0], w = [2.0]))
add(unread_fixed, "unread_fixed, none", (; t = 0.1, v = [0.5, 1.0, 2.0], w = Float64[]))
add(unread_fixed, "unread_fixed, two", (; t = 0.5, v = [0.5, 1.0, 2.0], w = [2.0]))

@testset "jax_source: vectors with storage and no entry" begin
    if rk_jax_available()
        # `:groups` runs the cells of `:padded`, so once is enough for it.
        ways = [(l, w) for l in (:padded, :groups, :chains) for w in ("jit", "plain", "batched") if l !== :groups || w == "jit"]
        jobs = [(; c..., layout, way, case) for (case, c) in enumerate(CASES) for (layout, way) in ways]
        sources = Dict{Any,Any}()
        got = rk_jax_evaluate_cases([(; src = get!(() -> jax_source(j.kernel; have = keys(j.args), want = :total,
                                                       data = Base.tail(keys(j.args)), plate_layout = j.layout), sources, (j.kernel, j.layout)),
                                        args = Any[values(j.args)...], grad = true, prepare = true, j.way) for j in jobs])
        # Julia's value and slope of each case, or its error.
        native = map(CASES) do c
            data = Base.tail(values(c.args))
            f = prepare(c.kernel; have = keys(c.args), want = :total)
            c.kernel === failing && return @test_throws DomainError f(c.args.x, data...)
            (f(c.args.x, data...), only(rk_fd_gradient(v -> f(v[1], data...), [c.args.x])))
        end
        @testset "$(j.name), $(j.layout), $(j.way)" for (j, g) in zip(jobs, got)
            if j.kernel === failing
                @test haskey(g, :error) && occursin("DomainError", string(g.error))
            else
                value, slope = native[j.case]
                @test haskey(g, :value) && isapprox(g.value, value; rtol = 1e-12)
                @test haskey(g, :grad) && isapprox(only(g.grad), slope; rtol = 1e-5, atol = 1e-6)
            end
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

# A packed row may compute one entry at a time. Exercise consumers that need
# an array, and checks that must run even when the consumer reads no entries.
@kernel selected_product(x::Float64, t::Float64, m::Matrix{Float64}) = begin
    kept = m[[x * t * i > 1.0 for i in 1:size(m, 1)], :]
    total = x + sum(kept * [x, 1.0])
end
@kernel checked_length(x::Float64, b::Rows) = begin
    z = plate(b) do y; length(sqrt.(y .* x)) * x + x; end
    total = sum(z)
end
@kernel checked_roots(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum(sqrt.(x .* y)); end
    total = sum(z)
end
@kernel two_rows(x::Float64, b::Rows, c::Rows) = begin
    z = plate(b, c) do y, w; sum(rooted.(y, w .* x)); end
    total = sum(z)
end
@kernel shared_empty(x::Float64, b::Rows, w::V) = begin
    z = plate(b, Ref(w)) do y, u; sum(y .* u .* x); end
    total = sum(z)
end
@traceable first_weight(p, w, x) = w[1] * p * x
@kernel empty_vectors(x::Float64, v::V, w::V) = begin
    total = x + sum(first_weight.(v, Ref(w), x)) + sum(((a, b) -> a * b * w[1] * x).(v, w))
end
@kernel empty_matrix(x::Float64, m::Matrix{Float64}, w::V) = begin
    total = x + sum((a -> w[1] * a * x).(m))
end
@traceable function branch_row(y, x)
    u = y .* x
    if sum(y) > 2.2
        u = u .+ 1.0
    end
    sum(log.(u))
end
@traceable function loop_row(y, x)
    u = y .* x
    for i in 1:3
        if i > 1
            u = u .* 1.1
        end
    end
    sum(sqrt.(u))
end
@kernel row_carries(x::Float64, b::Rows) = begin
    z = plate(b) do y; branch_row(y, x) + loop_row(y, x); end
    total = sum(z)
end
@kernel adjoint_sum(x::Float64, b::Rows) = begin
    z = plate(b) do y; sum((y .* x)'); end
    total = sum(z)
end
@kernel adjoint_products(x::Float64, b::Rows) = begin
    z = plate(b) do y
        m = (y .* x) * y'
        r = x .* (y .* x)'
        sum(m .* y') + sum(sqrt.(r)) + sum(log.(y' .* x)) + 10 * size(r, 1) + size(r, 2)
    end
    total = sum(z)
end
@kernel row_updates(x::Float64, b::Rows) = begin
    z = plate(b) do y
        begin
            u = copy(y)
            for i in eachindex(y)
                u[i] = x * y[i]
            end
            s = [x, x, x]
            s[1:length(y)] = y
            sum(u) + sum(s .* [1.0, 2.0, 3.0])
        end
    end
    total = sum(z)
end
@kernel dotted_updates(x::Float64, b::Rows) = begin
    z = plate(b) do y
        begin
            u = zeros(length(y))
            u .= y .* x
            v = y .* x
            v[1:0] .= 0.0
            sum(log.(u)) + sum(log.(v))
        end
    end
    total = sum(z)
end
@kernel row_operations(x::Float64, b::Rows) = begin
    z = plate(b) do y
        sum(diff(y .* x)) + sum(diff(y)) * x + sum(cumsum(y)) * x + sum(max.(y, y .* x, y .- 1.0))
    end
    total = sum(z)
end
@kernel joined_floats(x::Float64, b::Vector{Vector{Float32}}) = begin
    z = plate(b) do y
        sum(cumsum(vcat(4.0, y)) .* x) + sum(sqrt.(x .* y))
    end
    total = sum(z)
end
@kernel integer_sums(x::Float64, b::Vector{Vector{Int32}}) = begin
    z = plate(b) do y; sum(sqrt.(x .* cumsum(y))); end
    total = sum(z)
end

@testset "JAX consumers of computed and empty rows" begin
    jobs, expected = NamedTuple[], Any[]
    x = 0.7
    function compare(kernel, data; layouts = (:chains,), failure = nothing, jax_failure = failure, options...)
        have = (:x, keys(data)...)
        f = prepare(kernel; have, want = :total)
        value(t) = f(t, values(data)...)
        reference = if failure === nothing
            (value(x), only(rk_fd_gradient(v -> value(v[1]), [x])))
        else
            @test_throws failure value(x)
            jax_failure
        end
        for layout in layouts
            src = jax_source(kernel; have, data = keys(data), want = :total, plate_layout = layout, options...)
            push!(jobs, (; src, args = Any[x, values(data)...], grad = true, prepare = true))
            push!(expected, (; kernel, layout, reference))
        end
    end
    layouts = (:chains, :padded, :groups)
    compare(selected_product, (; t = 0.1, m = [NaN 2.0; 3.0 4.0]); layouts)
    compare(selected_product, (; t = 0.8, m = [NaN 2.0; 3.0 4.0]); layouts)
    compare(checked_length, (; b = [[1.0], [-2.5, 1.0], Float64[]]); failure = DomainError)
    compare(checked_roots, (; b = gaps); rejecting = (:kernel,), runtime_checks = :nan)
    compare(two_rows, (; b = [[1.0], [2.0]], c = none))
    compare(two_rows, (; b = none, c = [[1.0], [2.0]]))
    compare(two_rows, (; b = [[1.0], [2.0, 3.0]], c = [[1.0], [1.0, 2.0, 3.0]]);
            failure = DimensionMismatch)
    compare(shared_empty, (; b = [[2.0], [3.0], Float64[]], w = Float64[]))
    compare(empty_vectors, (; v = Float64[], w = Float64[]); layouts)
    for m in (zeros(0, 2), zeros(2, 0))
        compare(empty_matrix, (; m, w = Float64[]); layouts)
    end
    # Julia changed the empty adjoint sum's error in 1.11. JAX still reports MethodError.
    base_error = try
        sum((last(gaps) .* x)')
    catch err
        err
    end
    @test base_error isa Union{MethodError,ArgumentError}
    native_error = base_error isa ArgumentError ? base_error : typeof(base_error)
    compare(adjoint_sum, (; b = gaps); layouts, failure = native_error, jax_failure = MethodError)
    compare(adjoint_products, (; b = full))
    compare(row_updates, (; b = full))
    for kernel in (row_carries, dotted_updates, row_operations)
        compare(kernel, (; b = gaps))
    end
    compare(joined_floats, (; b = [Float32[0.55, 0.8, 0.0623], Float32[1.235]]); layouts)
    compare(integer_sums, (; b = [Int32[2147483647, 5], Int32[1], Int32[]]); layouts)
    if rk_jax_available()
        got = rk_jax_evaluate_cases(jobs)
        @testset "$(c.kernel), $(c.layout)" for (c, result) in zip(expected, got)
            if c.reference isa Type
                @test haskey(result, :error) && occursin(string(c.reference), result.error)
            else
                value, slope = c.reference
                @test haskey(result, :value) && isapprox(result.value, value; rtol = 1e-12, atol = 1e-12)
                @test haskey(result, :grad) && isapprox(only(result.grad), slope; rtol = 1e-5, atol = 1e-6)
            end
        end
    end
end

@testset "Only requested indices and active checked entries run" begin
    checked = jax_source(checked_roots; have = (:x, :b), data = (:b,), want = :total,
                         plate_layout = :chains, runtime_checks = :checkify)
    marked = jax_source(checked_roots; have = (:x, :b), data = (:b,), want = :total,
                        plate_layout = :chains, runtime_checks = :nan, rejecting = (:kernel,))
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "checked_rows.py"), checked)
            write(joinpath(dir, "nan_rows.py"), marked)
            write(joinpath(dir, "checkrows.py"), raw"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify
import checked_rows as checked
import nan_rows as marked

# A computed row should evaluate just the requested entries, including
# when the source has entries but the index vector is empty.
def gather(x, i, length=3):
    def read(k):
        checkify.check(k == 1, "read unrelated entry")
        return (k + 1) * x
    row = checked._RKChainRow(length, 3, jnp.float64, read)
    return jnp.sum(row[i])

call = jax.jit(checkify.checkify(jax.value_and_grad(gather)))
for index, expected in ((1, (4., 2.)), ([], (0., 0.)), ([1, 1], (8., 4.))):
    error, actual = call(2., jnp.array(index, dtype=int))
    error.throw()
    np.testing.assert_allclose(actual, expected)
error, _ = call(2., jnp.array([0]))
assert "read unrelated entry" in error.get()
# Empty logical row with space for three entries. The traced read must
# contribute neither an error nor a gradient for the padding.
error, actual = call(2., jnp.array([0, 1, 2]), 0)
error.throw()
np.testing.assert_allclose(actual, (0., 0.))

rows = [np.array([1., 4.]), np.array([]), np.array([9.])]
def score(module):
    data = module.prepare_data(b=rows)
    return jax.value_and_grad(lambda x: module.kernel(x, **data))

run = jax.jit(checkify.checkify(score(checked)))
error, result = run(1.)
error.throw()
np.testing.assert_allclose(result, (6., 3.))
error, _ = run(-1.)
assert "DomainError" in error.get()
run = jax.jit(score(marked))
np.testing.assert_allclose(run(1.), (6., 3.))
assert np.isnan(run(-1.)[0])
""")
            @test rk_jax_passes(`$(joinpath(dir, "checkrows.py"))`)
        end
    end
end
end
