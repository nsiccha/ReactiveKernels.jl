module JAXJuliaResultsTests
# Programs whose generated module gave another result than Julia, silently:
# counts stored as truth values, a sum started from the integer 0 and
# truncated at each step, two columns swapped through a NumPy slice, `all` of
# an empty ragged row, the far tail of the beta distribution and `false`
# times an infinite number. Each case runs in Julia and as a module; where
# Julia throws, the module raises.

using ReactiveKernels, SpecialFunctions, LinearAlgebra, Test
include("jax_python.jl")

const V, M, I = Vector{Float64}, Matrix{Float64}, Vector{Int}
const Rows = Vector{V}
const CASES = NamedTuple[]
# `kernel` at `args`, of which `data` go through `prepare_data`; `grad`
# compares the gradient over the first argument with Julia's differences, or
# is that gradient where they do not exist (as Enzyme computes it in Julia).
case(name, kernel, args; have, data = (), want = :total, grad = false) =
    push!(CASES, (; name, kernel, args, have, data, want, grad))

# --- a count is an integer -------------------------------------------------

@kernel counts(a::V, g::I, K::Int) = begin
    n = [sum(g[i] == k for i in eachindex(g)) for k in 1:K]
    total = sum(n .* a)
    return total
end
@kernel counts_traced(a::V, x::V) = begin
    n = [sum(a[1] * x[i] > k for i in eachindex(x)) for k in 1:2]
    total = sum(n .* a)
    return total
end
@kernel narrow_sum(a::Float64, x::Vector{Int8}) = begin
    n = sum(x[i] for i in eachindex(x))
    total = a * n
    return total
end
@kernel row_counts(a::Float64, rows::Rows) = begin
    cells = plate(rows, Ref(a)) do r, a
        sum(a .* r .> 0) * a
    end
    total = sum(cells)
    return total
end
@kernel sum_along(a::Float64, A::M) = begin
    n = sum(a .* A .> 0; dims = 1)
    total = a * sum(n .+ n)
    return total
end
@kernel running_sum_along(a::Float64, A::M) = begin
    n = cumsum(a .* A .> 0; dims = 1)
    total = a * sum(n .+ n)
    return total
end
case("counts of a generator", counts, ([1.0, 10.0], [1, 1, 1, 2], 2); have = (:a, :g, :K), data = (:g, :K), grad = true)
case("counts of a traced generator", counts_traced, ([1.0, 10.0], [0.5, 1.5, 2.5, 3.5]); have = (:a, :x), data = (:x,))
case("a sum of Int8", narrow_sum, (1.0, Int8[100, 100]); have = (:a, :x), data = (:x,))
case("counts in ragged rows", row_counts, (2.0, [[1.0, 2.0, -1.0], [3.0], Float64[]]); have = (:a, :rows), data = (:rows,), grad = true)
case("counts along an axis", sum_along, (1.0, [1.0 -2.0 3.0; 3.0 4.0 5.0]); have = (:a, :A), data = (:A,))
case("running counts along an axis", running_sum_along, (1.0, [1.0 -2.0 3.0; 3.0 4.0 5.0]); have = (:a, :A), data = (:A,))

# --- two `Bool` arrays multiply as integers --------------------------------

@kernel agreement(a::Float64, u::V, v::V) = begin
    total = a * dot(a .* u .> 0, a .* v .> 0)
    return total
end
@kernel hits(a::Float64, A::M, v::V) = begin
    total = a * sum((a .* A .> 0) * (a .* v .> 0))
    return total
end
@kernel joint_hits(a::Float64, A::M) = begin
    total = a * sum((a .* A .> 0) * (a .* A' .> 0))
    return total
end
case("dot of two Bool vectors", agreement, (1.0, [1.0, 2.0, -1.0], ones(3)); have = (:a, :u, :v), data = (:u, :v))
case("a Bool matrix times a Bool vector", hits, (1.0, [1.0 -2.0 3.0; 3.0 4.0 5.0], ones(3)); have = (:a, :A, :v), data = (:A, :v))
case("a Bool matrix times a Bool matrix", joint_hits, (1.0, [1.0 -2.0 3.0; 3.0 4.0 5.0]); have = (:a, :A), data = (:A,))

# --- a loop whose local starts as an integer -------------------------------

@traceable function row_total(row)
    s = 0
    for j in eachindex(row)
        s += row[j]
    end
    s
end
@traceable function row_product(row)
    s = 1
    for j in eachindex(row)
        s *= row[j]
    end
    s
end
@traceable function positive_total(row)
    s = 0
    for j in eachindex(row)
        if row[j] > 0
            s += row[j]
        end
    end
    s
end
@traceable function lagged_total(row)
    a = 0; b = 0
    for j in eachindex(row)
        b += a
        a += row[j]
    end
    b
end
@traceable function pair_total(row)
    s = (0, 1)
    for j in eachindex(row)
        s = (s[1] + row[j], s[2] * row[j])
    end
    s[1] + s[2]
end
@traceable function record_total(row)
    s = (; sum = 0, product = 1)
    for j in eachindex(row)
        s = (; sum = s.sum + row[j], product = s.product * row[j])
    end
    s.sum + s.product
end
@traceable function nested_total(row)
    s = 0
    for j in eachindex(row)
        for k in 1:2
            s += k * row[j]
        end
    end
    s
end
@traceable function total_to_one(row)
    s = 0
    for j in eachindex(row)
        s += row[j]
        s > 1 && break
    end
    s
end
@traceable function while_total(row)
    s = 0
    i = 1
    while s < 1 && i <= length(row)
        s += row[i]
        i += 1
    end
    s
end
@traceable function count_positive(row)
    c = 0
    for j in eachindex(row)
        c += row[j] > 0
    end
    c
end
@traceable function first_step(row)
    s = 0
    n = 0
    for j in eachindex(row)
        n += s isa Int ? 1 : 0
        s += row[j]
    end
    n + s
end
const LOOPS = (:row_total, :row_product, :positive_total, :lagged_total, :pair_total, :record_total, :nested_total, :total_to_one,
               :while_total, :count_positive)
const LOOP_ROWS = [[0.5, 0.5], [0.25, 0.5, 0.75], [-1.0]]
for f in LOOPS
    differentiable = !(f in (:while_total, :count_positive))
    ragged, whole = Symbol(:ragged_, f), Symbol(:whole_, f)
    @eval @kernel $ragged(a::Float64, rows::Rows) = begin
        cells = plate(rows, Ref(a)) do row, a
            $f(a .* row)
        end
        total = sum(cells)
        return total
    end
    @eval @kernel $whole(a::Float64, x::V) = begin
        total = $f(a .* x)
        return total
    end
    # JAX's `while_loop` has no reverse-mode gradient, and a count none at all.
    @eval case($("$f of ragged rows"), $ragged, (1.0, LOOP_ROWS); have = (:a, :rows), data = (:rows,), grad = $differentiable)
    @eval case($("$f of a vector"), $whole, (1.0, LOOP_ROWS[2]); have = (:a, :x), data = (:x,), grad = $differentiable)
end
@kernel asks_type(a::Float64, x::V) = begin
    total = first_step(a .* x)
    return total
end

# --- `prepare_data` copies what Julia copies -------------------------------

@traceable function swap_ends(A)
    B = copy(A)
    n = size(B, 2)
    tmp = B[:, 1]
    B[:, 1] = B[:, n]
    B[:, n] = tmp
    B
end
@traceable function swap_at_once(A)
    B = copy(A)
    B[:, 1], B[:, 2] = B[:, 2], B[:, 1]
    B
end
@traceable function shift_rows(A)
    B = copy(A)
    previous = B[1, :]
    for i in 2:size(B, 1)
        current = B[i, :]
        B[i, :] = previous
        previous = current
    end
    B
end
@traceable function pushed_columns(A)
    B = copy(A)
    columns = Vector{Float64}[]
    for k in 1:size(B, 2)
        push!(columns, B[:, k])
    end
    B[1, 2] = 90.0
    [columns[k][i] for i in 1:size(B, 1), k in 1:size(B, 2)]
end
@traceable function mapped_columns(A)
    B = copy(A)
    columns = map(1:size(B, 2)) do k
        B[:, k]
    end
    B[1, 2] = 90.0
    [columns[k][i] for i in 1:size(B, 1), k in 1:size(B, 2)]
end
@traceable function permuted(A)
    B = copy(A)
    P = permutedims(B)
    B[1, 2] = 90.0
    P
end
@traceable function collected(A)
    B = copy(A)
    C = collect(B)
    C[1, 2] = 90.0
    B
end
@traceable function filled_columns(A)
    B = zeros(size(A, 1), 2)
    for j in 1:2
        v = view(B, :, j)
        for i in eachindex(v)
            v[i] = A[i, 1] * j
        end
    end
    B
end
@traceable function written_view(A)
    B = A .* 1.0
    w = @view B[2, :]
    w[1] = 90.0
    B
end
@traceable function written_vector(A)
    B = copy(A)
    w = vec(B)
    w[3] = 90.0
    B
end
@traceable function read_vector(A)
    B = copy(A)
    w = vec(B)
    B[1, 2] = 90.0
    hcat(w[1:2], w[3:4])
end
@traceable function written_entry(A)
    C = [A[:, k] for k in 1:2]
    r = C[1]
    r[1] = 90.0
    hcat(C[1], C[2])
end
@traceable function set_row!(M, i)
    r = view(M, i, :)
    for k in eachindex(r)
        r[k] = 10.0 * k
    end
    nothing
end
@traceable function row_by_helper(A)
    B = copy(A)
    set_row!(B, 2)
    B
end
@traceable function converted(A)
    B = copy(A)
    C, D = Float64.(B), Matrix(B)
    B[1, 2] = 90.0
    C .+ D
end
@traceable function seen_through_view(A)
    B = copy(A)
    w = @view B[:, 2]
    B[1, 2] = 90.0
    hcat(w, w)
end
@traceable function picked_total(A)
    picked = Int[]
    for i in 1:size(A, 1)
        A[i, 1] > 0 && push!(picked, i)
    end
    totals = map(1:2) do k
        sum(2 .* picked) + k
    end
    A .* totals'
end
for f in (:swap_ends, :swap_at_once, :shift_rows, :pushed_columns, :mapped_columns, :permuted, :collected,
          :seen_through_view, :picked_total, :filled_columns, :written_view, :written_vector, :read_vector,
          :written_entry, :row_by_helper, :converted)
    name = Symbol(:host_, f)
    @eval @kernel $name(W::M, A::M) = begin
        S = $f(A)
        total = sum(W .* S)
        return total
    end
    @eval case($("$f in prepare_data"), $name, ([1.0 10.0; 100.0 1000.0], [1.0 2.0; 3.0 4.0]); have = (:W, :A), data = (:A,))
end
for f in (:maximum, :minimum)
    name = Symbol(:generator_, f)
    @eval @kernel $name(b::Float64, x::V) = begin
        total = b + $f(x[i] for i in eachindex(x))
        return total
    end
    @eval case($("$f of a generator with NaN"), $name, (1.0, [1.0, NaN, 2.0]); have = (:b, :x), data = (:x,))
    @eval case($("$f of a generator"), $name, (1.0, [1.0, 3.0, 2.0]); have = (:b, :x), data = (:x,))
    @eval case($("$f of an empty generator"), $name, (1.0, Float64[]); have = (:b, :x), data = (:x,))
end

# --- an empty ragged row ---------------------------------------------------

for (f, op) in ((:all, :>), (:any, :(==)))
    name = Symbol(f, :_in_rows)
    @eval @kernel $name(s::Float64, rows::Rows) = begin
        cells = plate(rows, Ref(s)) do r, s
            $f(broadcast($op, s .* r, 0)) ? 1.0 : 0.0
        end
        total = sum(cells)
        return total
    end
    @eval case($("$f of an empty row"), $name, (1.0, [[1.0, 2.0], Float64[]]); have = (:s, :rows), data = (:rows,))
    @eval case($("$f of rows"), $name, (1.0, [[1.0, 0.0], [1.0, -2.0, 3.0], [3.0]]); have = (:s, :rows), data = (:rows,))
end
for f in (:maximum, :minimum, :first, :last)
    name = Symbol(f, :_in_rows)
    @eval @kernel $name(s::Float64, rows::Rows) = begin
        cells = plate(rows, Ref(s)) do r, s
            $f(s .* r)
        end
        total = sum(cells)
        return total
    end
    @eval case($("$f of an empty row"), $name, (1.0, [[1.0, 2.0], Float64[]]); have = (:s, :rows), data = (:rows,))
    @eval case($("$f of rows"), $name, (1.0, [[1.0, 2.0], [3.0]]); have = (:s, :rows), data = (:rows,), grad = true)
end
@kernel dot_of_rows(s::Float64, rows::Rows, others::Rows) = begin
    cells = plate(rows, others, Ref(s)) do r, o, s
        dot(s .* r, o)
    end
    total = sum(cells)
    return total
end
case("dot of rows", dot_of_rows, (1.0, [[1.0, 2.0], [3.0]], [[1.0, 2.0], [3.0]]); have = (:s, :rows, :others), data = (:rows, :others), grad = true)
case("dot of unequal rows", dot_of_rows, (1.0, [[1.0, 2.0], [3.0]], [[1.0, 2.0], [3.0, 4.0]]); have = (:s, :rows, :others), data = (:rows, :others))
@kernel lagged(s::Float64, x::V) = begin
    path = scan(eachindex(x); init = 0.0, history = 0.0) do c, t, earlier
        next = s * x[t] + earlier[t - 1]
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel lagged_after_first(s::Float64, x::V) = begin
    path = scan(eachindex(x); init = 0.0, history = 0.0) do c, t, earlier
        next = s * x[t] + (t > 1 ? earlier[t - 1] : 0.0)
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel lagged_otherwise(s::Float64, x::V) = begin
    path = scan(eachindex(x); init = 0.0, history = 0.0) do c, t, earlier
        next = s * x[t] + (t == 1 ? 0.0 : earlier[t - 1])
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel lagged_twice(s::Float64, x::V) = begin
    path = scan(eachindex(x); init = 0.0, history = 0.0) do c, t, earlier
        next = s * x[t] + (t > 2 ? earlier[t - 1] - 0.5 * earlier[t - 2] : 0.0)
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel lagged_in_a_conjunction(s::Float64, x::V) = begin
    path = scan(eachindex(x); init = 0.0, history = 0.0) do c, t, earlier
        next = s * x[t] + ((t >= 2 && x[t] > 0) ? earlier[t - 1] : 0.0)
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel lagged_too_early(s::Float64, x::V) = begin
    path = scan(eachindex(x); init = 0.0, history = 0.0) do c, t, earlier
        next = s * x[t] + (t > 1 ? earlier[t - 2] : 0.0)
        (next, next)
    end
    total = sum(path)
    return total
end
@kernel lagged_by_another(s::Float64, x::V) = begin
    path = scan(eachindex(x); init = 0.0, history = 0.0) do c, t, earlier
        next = s * x[t] + (x[t] > 0 ? earlier[t - 1] : 0.0)
        (next, next)
    end
    total = sum(path)
    return total
end
case("a history read before its start", lagged, (1.0, [1.0, 2.0]); have = (:s, :x), data = (:x,))
case("a history read after its start", lagged_after_first, (1.0, [1.0, 2.0, 4.0]); have = (:s, :x), data = (:x,), grad = true)
case("a history read unless at its start", lagged_otherwise, (1.0, [1.0, 2.0, 4.0]); have = (:s, :x), data = (:x,), grad = true)
case("two history reads after their start", lagged_twice, (1.0, [1.0, 2.0, 4.0]); have = (:s, :x), data = (:x,), grad = true)
case("a history read under two conditions", lagged_in_a_conjunction, (1.0, [1.0, 2.0, -4.0]); have = (:s, :x), data = (:x,), grad = true)
case("a condition that lets one read before the start", lagged_too_early, (1.0, [1.0, 2.0, 4.0]); have = (:s, :x), data = (:x,))
case("a condition on data before the start", lagged_by_another, (1.0, [1.0, 2.0, 4.0]); have = (:s, :x), data = (:x,))
case("a condition on data after the start", lagged_by_another, (1.0, [-1.0, 2.0, 4.0]); have = (:s, :x), data = (:x,), grad = true)

# --- the upper tail of the beta distribution -------------------------------

@kernel upper_tail(x::Float64, a::Float64, b::Float64) = begin
    total::Float64 = log(last(beta_inc(a, b, x)))
    return total
end
@kernel lower_tail(x::Float64, a::Float64, b::Float64) = begin
    total::Float64 = log(first(beta_inc(a, b, x)))
    return total
end
case("the upper beta tail", upper_tail, (0.9, 2.0, 50.0); have = (:x, :a, :b), grad = true)
case("the upper beta tail near one half", upper_tail, (0.4, 2.0, 3.0); have = (:x, :a, :b), grad = true)
case("the lower beta tail", lower_tail, (0.1, 50.0, 2.0); have = (:x, :a, :b), grad = true)

# --- `false` times an infinite number --------------------------------------

@kernel masked_log(p::V, y::I) = begin
    total = sum((y .== 0) .* log.(p))
    return total
end
@kernel masked_log_cells(p::V, y::I) = begin
    cells = plate(p, y) do pi, yi
        (yi == 0) * log(pi) + (yi > 0) * sqrt(pi + yi)
    end
    total = sum(cells)
    return total
end
@kernel masked_log_generator(p::V, y::I) = begin
    total = sum((y[i] == 0) * log(p[i]) for i in eachindex(p))
    return total
end
@traceable function masked_log_total(p, y)
    s = 0.0
    for i in eachindex(p)
        s += log(p[i]) * (y[i] == 0)
    end
    s
end
@kernel masked_log_loop(p::V, y::I) = begin
    total = masked_log_total(p, y)
    return total
end
@kernel masked_scaled_log(s::Float64, y::I, x::V) = begin
    total = sum((y .== 0) .* log.(s .* x))
    return total
end
@kernel masked_picked_log(p::V, y::I, g::I) = begin
    total = sum((y .== 0) .* (y .< 5) .* log.(p[g] ./ sum(p)))
    return total
end
@kernel flag_times(x::Float64, b::Bool) = begin
    total = b * x
    return total
end
@kernel times_flag(x::Float64, b::Bool) = begin
    total = x * b
    return total
end
@kernel flag_times_two(x::Float64, b::Bool, z::Float64) = begin
    total = b * x * z
    return total
end
@kernel flags_dot(x::V, b::Vector{Bool}) = begin
    total = dot(b, x)
    return total
end
@kernel flags_matrix(x::V, B::Matrix{Bool}) = begin
    total = sum(B * x)
    return total
end
@kernel masked_log_data(s::Float64, y::I, p::V) = begin
    w = (y .== 0) .* log.(p)
    total = s * sum(w)
    return total
end
for (name, k) in (("a mask of an infinite log", masked_log), ("masks in cells", masked_log_cells),
                  ("a mask in a generator", masked_log_generator), ("a mask in a loop", masked_log_loop))
    slope = k === masked_log_cells ? 0.5 / sqrt(3) : 0.0
    case(name, k, ([0.5, 0.0], [0, 3]); have = (:p, :y), data = (:y,), grad = [2.0, slope])
end
case("a mask of the log of a product", masked_scaled_log, (2.0, [0, 3], [0.5, 0.0]); have = (:s, :y, :x), data = (:y, :x), grad = 0.5)
case("two masks of the log of an entry", masked_picked_log, ([0.5, 0.25, 0.0], [0, 3, 0], [1, 3, 2]); have = (:p, :y, :g),
     data = (:y, :g), grad = [2 - 2 / 0.75, 4 - 2 / 0.75, -2 / 0.75])
case("a mask of a finite log", masked_log, ([0.5, 0.25], [0, 3]); have = (:p, :y), data = (:y,), grad = true)
for x in (-Inf, Inf, NaN, -2.0), b in (false, true)
    case("$b * $x", flag_times, (x, b); have = (:x, :b))
    case("$x * $b", times_flag, (x, b); have = (:x, :b))
end
case("false * Inf * 2", flag_times_two, (Inf, false, 2.0); have = (:x, :b, :z))
case("true * 3 * 2", flag_times_two, (3.0, true, 2.0); have = (:x, :b, :z), grad = true)
case("dot of a mask and Inf", flags_dot, ([Inf, 2.0], [false, true]); have = (:x, :b))
case("dot of a mask", flags_dot, ([1.0, 2.0], [false, true]); have = (:x, :b), grad = true)
case("a Bool matrix times Inf", flags_matrix, ([Inf, 2.0], [false true; false false]); have = (:x, :B))
case("a Bool matrix times a vector", flags_matrix, ([1.0, 2.0], [false true; true true]); have = (:x, :B), grad = true)
case("a mask in prepare_data", masked_log_data, (1.0, [0, 3], [0.5, 0.0]); have = (:s, :y, :p), data = (:y, :p))

source(c) = isempty(c.data) ? jax_source(c.kernel; c.have, c.want) : jax_source(c.kernel; c.have, c.want, c.data)
close_to(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-10, atol = 1e-12)
differences(f, u::Number) = first(rk_fd_gradient(v -> f(v[1]), [u]))
differences(f, u) = rk_fd_gradient(f, u)

@testset "generated modules give Julia's results" begin
    if !rk_jax_available()
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    else
        got = rk_jax_evaluate_cases([(; src = source(c), c.args, grad = c.grad !== false, prepare = !isempty(c.data))
                                     for c in CASES])
        @testset "$(c.name)" for (c, g) in zip(CASES, got)
            native(u) = prepare(c.kernel; want = c.want)(u, c.args[2:end]...)
            expected = try
                native(c.args[1])
            catch e
                e
            end
            if expected isa Exception
                @test haskey(g, :error)
            else
                @test haskey(g, :value) && close_to(g.value, expected)
                c.grad === false && continue
                @test haskey(g, :grad) && (c.grad === true ?
                    isapprox(g.grad, differences(native, c.args[1]); rtol = 1e-5, atol = 1e-6) :
                    isapprox(g.grad, c.grad; rtol = 1e-12))
            end
        end
    end
end

@testset "a condition that rules out a read before the start leaves no check" begin
    checks(k) = occursin("read before its first entry", jax_source(k; have = (:s, :x), want = :total, data = (:x,)).text)
    @test !any(checks, (lagged_after_first, lagged_otherwise, lagged_twice, lagged_in_a_conjunction))
    @test all(checks, (lagged, lagged_too_early, lagged_by_another))
end

@testset "a loop that asks for the changing type of its local is refused" begin
    @test_throws JAXEmissionError jax_source(asks_type; have = (:a, :x), want = :total, data = (:x,))
end

end
