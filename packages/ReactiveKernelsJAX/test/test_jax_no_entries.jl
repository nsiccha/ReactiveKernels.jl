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
end
