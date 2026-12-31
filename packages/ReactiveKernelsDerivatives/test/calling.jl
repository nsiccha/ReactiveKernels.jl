# Kernels that call functions, for the number type `T` of the module this file is
# included in.

using ReactiveKernels
using LinearAlgebra: dot, LowerTriangular, Symmetric, cholesky, logdet

const V = Vector{T}

# --- helpers whose source is recorded, and plain ones ------------------------------

ReactiveKernels.@traceable softened(x, s) = begin
    z = x / s
    z * z / (1 + abs(z))
end
plain(x, s) = (z = x - s; z * exp(-z^2))
nested_twice(x, s) = plain(softened(x, s), s) + x
with_default(x, s = 2) = s * x^2
function returns_early(x, s)
    x < 0 && return -x * s
    y = x > 1 ? x * s : x + s
    return y * y
end
function several(x, s)
    total, product = x + s, x * s
    return total, (product, x / s)
end
uses_several(x, s) = ((total, rest) = several(x, s); total * rest[1] - rest[2])
any_number_of(xs...) = xs[1] * xs[2] + length(xs)
ReactiveKernels.@traceable squared_distance(x, y) = sum(abs2, x .- y) / length(x)
standardized(x, m) = (x .- m) ./ exp.(m .* 2)
picks_method(x, k::AbstractFloat) = x * k
picks_method(x, k::Integer) = x * k * k
ReactiveKernels.@traceable declares_result(x)::Float32 = x / 2
ReactiveKernels.@traceable whole_number(x)::Int = round(x)
ignores_entries(x, s) = 2s
constant_entries(x) = 3.0
# Throws for a scale below zero, but only where an entry calls it.
times_log(x, s) = x * log(s)
ReactiveKernels.@traceable function sum_in_a_loop(x)
    s = zero(eltype(x))
    for i in eachindex(x)
        s += x[i]^2
    end
    s
end

@kernel recorded(q::V, y::V) = begin
    lp = softened(q[1], q[2])
end
@kernel lowered(q::V, y::V) = begin
    lp = plain(q[1], q[2]) * nested_twice(q[2], q[1])
end
@kernel default_argument(q::V, y::V) = begin
    lp = with_default(q[1]) + with_default(q[2], y[1])
end
@kernel early_return(q::V, y::V) = begin
    lp = returns_early(q[1], q[2]) + returns_early(-q[1], q[2]) + returns_early(4 * q[1], q[2])
end
@kernel tuple_result(q::V, y::V) = begin
    lp = uses_several(q[1], q[2])
end
@kernel last_arguments(q::V, y::V) = begin
    lp = any_number_of(q[1], q[2], y[1])
end
@kernel whole_arrays(q::V, y::V) = begin
    lp = -squared_distance(q, y) + sum(standardized(q, y[1])) + sum(standardized(y, q[1]))
end
@kernel dotted_helper(q::V, y::V) = begin
    lp = sum(plain.(q, y)) + sum(softened.(q, q[1]))
end
@kernel converted_result(q::V, y::V) = begin
    lp = q[1] * declares_result(q[2])
end
# All three arms, with the number that all entries share in each place.
@kernel dotted_branch(q::V, y::V) = begin
    lp = sum(returns_early.(q, q[2])) + sum(returns_early.(y, q[1])) + sum(returns_early.(q, q))
end
sign_apart(x) = signbit(x) ? -x : 2x
# Whole numbers made from moving ones, none of them from their bits. No point of the
# tests is where one of them jumps.
steps_of(x) = round(Int, 4x) + floor(Int, x) + trunc(Int, x)
@kernel whole_numbers(q::V, y::V) = begin
    lp = q[argmax(q)] * steps_of(q[2]) + sum(q[sortperm(q)] .* y) + sum(steps_of.(q) .* q)
end
@kernel sign_of_a_number(q::V, y::V) = begin
    lp = sign_apart(q[1]) * q[2] + sum(sign_apart.(q .* y))
end
@kernel only_for_entries(q::V, y::V) = begin
    lp = sum(times_log.(q, y[1]))
end
@kernel loop_in_a_helper(q::V, y::V) = begin
    lp = sum_in_a_loop(q .* y) * q[1]
end
# The whole number does not move with `q[2]`.
@kernel rounded_result(q::V, y::V) = begin
    lp = q[1] * whole_number(q[2]) + q[2] * y[1]
end
@kernel shape_of_the_call(q::V, y::V) = begin
    lp = sum(ignores_entries.(q, y[1] * q[2])) + sum(constant_entries.(q)) * q[1]
end

# Keywords: given, filled in, and with a default that reads another one.
scaled(x; by = 2, plus = by + 1) = x * by + plus
ReactiveKernels.@traceable shifted(x; by = 1) = x - by
with_keywords(x, s) = scaled(x; by = s) * x + shifted(s; by = x^2)
@kernel keywords(q::V, y::V) = begin
    lp = scaled(q[1]; by = q[2]) + scaled(q[2]) * scaled(q[1]; plus = q[1] * q[2]) + shifted(q[1]; by = q[2])
end
# All of them given, in another order, and one that has no default.
needs(x; by, plus = 1) = x * by + plus
@kernel all_keywords_given(q::V, y::V) = begin
    lp = scaled(q[1]; plus = q[2], by = y[1]) + needs(q[1]; by = q[2]) * needs(q[2]; by = 2, plus = q[1])
end
@kernel a_keyword_it_has_not(q::V) = begin
    lp = needs(q[1]; by = q[2], off = 1.0)
end
@kernel a_keyword_is_missing(q::V) = begin
    lp = needs(q[1]; plus = q[2])
end
@kernel keywords_in_a_helper(q::V, y::V) = begin
    lp = with_keywords(q[1], q[2]) + sum(with_keywords.(q, y))
end
@kernel keywords_in_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        with_keywords(yi * q[1], q[2])
    end
    lp = sum(cells)
end
largest_from(x) = maximum(x; init = zero(eltype(x)))
@kernel keyword_of_base(q::V, y::V) = begin
    lp = largest_from(q)
end

# The same helpers in the cells of a plate: over its arrays, with what the cells
# share, and with an array that every cell reads whole.
ReactiveKernels.@traceable weighted(x, weights) = x * sum(weights) + x^2
@kernel recorded_in_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        softened(yi * q[1], 1 + q[2]^2) + nested_twice(q[1], yi)
    end
    lp = sum(cells)
end
@kernel shared_in_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        plain(q[1], q[2]) * yi
    end
    lp = sum(cells) + q[1]
end
@kernel branch_in_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        returns_early(yi * q[1], q[2])
    end
    lp = sum(cells)
end
@kernel array_in_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        weighted(yi * q[1], q)
    end
    lp = sum(cells)
end
# One part of the tuple belongs to the cell, the other to all of them.
of_a_pair(p, s) = p[1] * p[2] + s * p[1]^2
@kernel tuple_in_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        of_a_pair((yi * q[1], q[2]), q[1])
    end
    lp = sum(cells)
end
@kernel only_for_cells(q::V, y::V) = begin
    cells = plate(y) do yi
        times_log(yi * q[1], q[2])
    end
    lp = sum(cells)
end
@kernel places_in_cells(q::V, k) = begin
    cells = plate(k) do ki
        plain(q[ki], q[1]) * ki
    end
    lp = sum(cells)
end
@kernel under_a_dot(q::V, k, x::V) = begin
    lp = sum(q[k] .* x)
end
@kernel by_its_field(q::V, k) = begin
    lp = q[k].re
end

# A kernel inside an expression, and in one arm of a branch.
@kernel square_and_more(x::T, s::T) = begin
    z = x * s
    r = z * z + exp(x)
end
@kernel calls_a_kernel(q::V, y::V) = begin
    lp = 2 * square_and_more(q[1], q[2]) + (y[1] > 0 ? square_and_more(q[2], y[1]) : q[1])
end
# A function that is a value: one without data, and one that closed over a number.
calls_a_value(f) = @kernel with_a_value(q::V, y::V) = begin
    lp = f(q[1]) * f(q[2]) + y[1]
end
const of_a_value = calls_a_value(x -> x^2 + exp(x))
const of_a_closure = let slope = T(3)
    calls_a_value(x -> slope * x + x^2)
end
# Data that a function closed over, over all entries.
over_all_entries(f) = @kernel over_entries(q::V, y::V) = begin
    lp = sum(f.(q) .* y)
end
const of_captured_data = let weights = (T(3), T(2))
    over_all_entries(x -> weights[1] * x + x^2 * weights[2])
end
@kernel chooses(q::Vector{Float64}, k) = begin
    lp = picks_method(q[1], k)
end

# --- loops in plain helpers -----------------------------------------------------------

total_of(x) = (s = zero(eltype(x)); for v in x; s += v; end; s)
function products(x)
    a = zeros(length(x), length(x))
    for j in eachindex(x)
        for i in 1:j
            a[i, j] = x[i] * x[j]
        end
    end
    a
end
by_place(x) = (s = zero(eltype(x)); for i in 1:length(x); s += x[i] * i; end; s)
by_horner(x) = (s = x[end]; for i in length(x)-1:-1:1; s = s * x[1] + x[i]; end; s)
function square_entries(x)
    for i in eachindex(x)
        x[i] = x[i]^2
    end
    sum(x)
end
function total_while(x)
    i, s = 1, 0.0
    while i <= length(x)
        s += x[i]
        i += 1
    end
    s
end
@kernel has_a_loop(q::Vector{Float64}) = begin
    lp = total_of(q)
end
@kernel rounded_total(q::V, y::V) = begin
    n::Int = round(Int, total_of(y .* q))
    lp = n * q[1]
end
@kernel own_matrix(q::Vector{Float64}) = begin
    lp = sum(products(q))
end
@kernel counts_up(q::Vector{Float64}) = begin
    lp = by_place(q)
end
@kernel counts_down(q::Vector{Float64}) = begin
    lp = by_horner(q)
end
@kernel squares_input(q::Vector{Float64}) = begin
    lp = square_entries(q)
end
@kernel has_a_while(q::Vector{Float64}) = begin
    lp = total_while(q)
end

# --- helpers that cannot be taken apart ----------------------------------------------

calls_itself(x, n) = n == 0 ? x : calls_itself(x * x, n - 1)
fills!(out, x) = (out .= x .* 2; out)
fills_a_new_one(x) = (out = zeros(length(x)); fills!(out, x); sum(out))
through_the_bits(x) = reinterpret(Float64, reinterpret(Int64, x) + 0) * 2.0
bits_of(x) = reinterpret(Int64, x)
bits_two_calls_away(x) = bits_of(x) + 0
from_far_bits(x) = reinterpret(Float64, bits_two_calls_away(x)) * 2.0
one_for_each(x) = x * rand()
@kernel recursive(q::Vector{Float64}) = begin
    lp = calls_itself(q[1], 3)
end
@kernel writes_an_array(q::Vector{Float64}) = begin
    lp = fills_a_new_one(q)
end
@kernel reads_bits(q::Vector{Float64}) = begin
    lp = through_the_bits(q[1])
end
make_a_number(i) = reinterpret(Float64, i)
from_given_bits(x, i) = x * reinterpret(Float64, i)
@kernel bits_in_a_helper(q::Vector{Float64}) = begin
    lp = make_a_number(bits_two_calls_away(q[1])) * 2.0
end
@kernel bits_under_a_dot(q::Vector{Float64}) = begin
    lp = sum(from_given_bits.(q, bits_two_calls_away(q[1])))
end
@kernel bits_out_of_a_branch(q::Vector{Float64}) = begin
    lp = begin
        i = q[2] > 0 ? bits_two_calls_away(q[1]) : 0
        reinterpret(Float64, i) * 2.0
    end
end
# Each in a statement of its own, whose result is a whole number.
@kernel bits_in_a_statement(q::Vector{Float64}) = begin
    i = bits_two_calls_away(q[1])
    lp = reinterpret(Float64, i) * q[2]
end
@kernel bits_of_a_sum(q::Vector{Float64}) = begin
    i = begin
        s = 0.0
        for x in q
            s += x
        end
        reinterpret(Int64, s)
    end
    lp = reinterpret(Float64, i) * q[2]
end
halves(x) = reinterpret(Tuple{UInt32,UInt32}, x)
@kernel bits_in_halves(q::Vector{Float64}) = begin
    h = halves(q[1])
    lp = reinterpret(Float64, h) * q[2]
end
@kernel read_from_a_text(q::Vector{Float64}) = begin
    lp = parse(Float64, string(q[1])) * q[2]
end
@kernel read_from_one_of_two(q::Vector{Float64}) = begin
    lp = parse(Float64, q[1] > 0 ? string(q[1]) : "1.0") * q[2]
end
# In a statement of its own nothing moving goes into the call.
@kernel read_in_a_statement(q::Vector{Float64}) = begin
    s = string(q[1])
    v = parse(Float64, s)
    lp = v * q[2]
end
@kernel read_by_its_digits(q::Vector{Float64}) = begin
    s = string(q[1])
    v = parse(Int, s[1:1])
    lp = v * q[2]
end
@kernel read_in_the_cells(q::Vector{Float64}, y::Vector{Float64}) = begin
    s = string(q[1])
    cells = plate(y) do yi
        parse(Float64, s) * yi
    end
    lp = sum(cells) * q[2]
end
@kernel read_from_a_buffer(q::Vector{Float64}) = begin
    s = string(q[1])
    v = begin
        io = IOBuffer()
        print(io, s)
        parse(Float64, String(take!(io)))
    end
    lp = v * q[2]
end
@kernel read_from_an_error(q::Vector{Float64}) = begin
    e = DomainError(q[1], "m")
    lp = e.val * q[2]
end
# A text that no moving number is in.
@kernel read_from_the_data(q::V, y::V) = begin
    lp = parse(Float64, string(round(y[1]))) * q[2]
end
# A text in the message of an error.
says_what(x, s) = s > 0 ? x * s : throw(DomainError(s, "the scale is $s"))
@kernel text_of_an_error(q::V, y::V) = begin
    lp = says_what(q[1], q[2])
end
# A call of C, about which nothing is known.
rounded_in_c(x) = ccall(:lrint, Clong, (Cdouble,), x)
@kernel calls_c(q::Vector{Float64}) = begin
    lp = rounded_in_c(q[1]) * q[2]
end
# The bits of the data are data.
@kernel bits_of_the_data(q::Vector{Float64}, k::Vector{Int}) = begin
    lp = q[1] * make_a_number(k[1]) + sum(from_given_bits.(q, k))
end
weighted_sum(x, w) = x * sum(w)
@kernel tuple_beside_an_array(q::V, y::V) = begin
    lp = sum(weighted_sum.(q, (y[1], y[2])))
end
@kernel reference_beside_an_array(q::V, y::V) = begin
    lp = sum(weighted_sum.(q, Ref(y)))
end
# What a function closed over is read when the gradient runs.
const of_a_reference = let factor = Ref(T(2))
    over_all_entries(x -> x * factor[])
end
@kernel reads_far_bits(q::Vector{Float64}) = begin
    lp = from_far_bits(q[1])
end
@kernel draws(q::Vector{Float64}) = begin
    lp = sum(one_for_each.(q))
end

# --- helpers that write ---------------------------------------------------------------

# Neither is 0 at 0: under a dot they run over the zeros of a triangle too.
above_zero(x) = x * x + cos(x)
ReactiveKernels.@traceable branches_at_zero(x) = x > 0 ? x * x : 1 - x
@kernel over_a_triangle(q::V, y::V) = begin
    A = q * y'
    lp = sum(above_zero.(LowerTriangular(A))) * q[1] + sum(branches_at_zero.(LowerTriangular(A)))
end
# A factorization made in one helper and read by another function.
factored(A, s) = cholesky(Symmetric(A .* s))
centered_density(x, F) = -(dot(x, F \ x) + logdet(F)) / 2
@kernel of_a_factorization(q::V, A::Matrix{T}) = begin
    F = factored(A, exp(q[1]))
    lp = centered_density(q, F) + logdet(factored(A, q[2]^2))
end
# Reading a field does not call the object.
mutable struct Counter
    by::T
    calls::Vector{Int}
end
(c::Counter)(x) = (c.calls[1] += 1; x * c.by)
by_of(c, x) = c.by * x
@kernel field_of_a_callable(q::V, c::Counter) = begin
    lp = by_of(c, q[1]) * q[2] + c.by
end

ReactiveKernels.@traceable put(x, q, v) = begin
    for k in eachindex(x)
        x[k] = q[k] * v
    end
    zero(v)
end
ReactiveKernels.@traceable put_data(x, v) = begin
    for k in eachindex(x)
        x[k] = v
    end
    zero(v)
end
ReactiveKernels.@traceable put_one(x, v) = begin
    x[1] = v
    zero(v)
end
ReactiveKernels.@traceable put_and_sum(x, q, v) = begin
    for k in eachindex(x)
        x[k] = q[k] * v
    end
    sum(x)
end
ReactiveKernels.@traceable under_another_name(x, v) = begin
    z = x
    z[1] = v
    zero(v)
end
ReactiveKernels.@traceable adds_to(x, v) = begin
    x[1] += v
    zero(v)
end
ReactiveKernels.@traceable written_and_back(x, v) = begin
    x[1] = v
    x
end
ReactiveKernels.@traceable in_a_tuple(xs, v) = begin
    xs[1][1] = v
    zero(v)
end
ReactiveKernels.@traceable by_a_keyword(v; into) = begin
    into[1] = v
    zero(v)
end
hands_on(x, q, v) = put(x, q, v) + zero(v)
plain_put(x, v) = (x[1] = v; zero(v))
fills_it(x, v) = (fill!(x, v); zero(v))
copies_into(x, q) = (copyto!(x, q); q[1])
sums_into(x, v) = (sum!(abs, x, [v v; v v]); zero(v))
with_a_dot(x, q, v) = (x .= q .* v; zero(v))
counts_and_puts(x, v) = (x[1] = v; length(x))
puts_by_map(x, v) = (map(k -> (x[k] = v), 1:1); zero(v))
# The array `x` is made in the statement and handed to the call.
const WRITING_CALLS = (writes_in_a_loop = :(put(x, q, y[1])), writes_data = :(put_data(x, y[1])), writes_one = :(put_one(x, q[2] * y[1])),
    writes_and_sums = :(put_and_sum(x, q, y[1])), writes_a_second_name = :(under_another_name(x, q[2])), adds_to_it = :(adds_to(x, q[2])),
    hands_it_back = :(sum(written_and_back(x, q[2]))), writes_in_a_tuple = :(in_a_tuple((x, 1), q[2])), writes_a_keyword = :(by_a_keyword(q[2]; into = x)),
    writes_by_another = :(hands_on(x, q, y[1])), writes_plainly = :(plain_put(x, q[2])), writes_by_fill = :(fills_it(x, q[2])),
    writes_by_copy = :(copies_into(x, q)), writes_behind_a_function = :(sums_into(x, q[2])), writes_by_a_dot = :(with_a_dot(x, q, y[1])), writes_and_counts = :(counts_and_puts(x, q[2])),
    writes_by_map = :(puts_by_map(x, q[2])))
# Julia's own functions, which are handed one that writes. And a dot over a tuple, which
# hands on the array in it: the method for a tuple writes nothing.
in_two_ways(x::AbstractVector, v) = (x[1] = v; zero(v))
in_two_ways(x::Tuple, v) = zero(v)
const WRITING_JULIAS = (writes_through_a_pipe = :(sum(x |> sort!)), writes_through_map = :(sum(map(reverse!, (x,))[1])),
    writes_in_a_tuple_under_a_dot = :(sum(in_two_ways.((x,), y))))
# These are refused for the `Ref` and for the generator.
const WRITING_ELSEWHERE = (writes_under_a_dot = :(sum(plain_put.(Ref(x), q))), writes_data_under_a_dot = :(sum(plain_put.(Ref(x), y))),
    writes_in_a_pass = :(sum(put_one(x, v) for v in y)))
for (name, call) in pairs((; WRITING_CALLS..., WRITING_ELSEWHERE...))
    @eval @kernel $name(q::V, y::V) = begin
        lp = begin
            x = q .* 2
            t = $call
            sum(x) * q[1] + t
        end
    end
end
for (name, call) in pairs(WRITING_JULIAS)
    @eval @kernel $name(q::V, y::V) = begin
        lp = begin
            x = y .* 2
            t = $call
            sum(x) * q[1] + t
        end
    end
end

ReactiveKernels.@traceable fills_its_own(q, v) = begin
    x = zeros(eltype(q), length(q))
    for k in eachindex(x)
        x[k] = q[k] * v
    end
    x
end
ReactiveKernels.@traceable into_a_copy(x, v) = begin
    z = copy(x)
    z[1] = v
    sum(z)
end
only_reads(x, v) = x[1] * v + sum(x)
smallest(y) = (z = copy(y); sort!(z); z[1])
# The array and the call are two statements of the kernel.
@kernel writes_for_another(q::V, y::V) = begin
    x = q .* 2
    t = put(x, q, y[1])
    lp = sum(x) * q[1] + t
end
@kernel writes_data_for_another(q::V, y::V) = begin
    x = y .* 2
    t = put_data(x, y[1])
    lp = sum(x) * q[1] + t
end
@kernel writes_in_a_cell(q::V, y::V) = begin
    x = q .* 2
    each = plate(q) do v
        put_one(x, v) + v
    end
    lp = sum(each) + sum(x)
end
# Plates that only data goes into.
@kernel cells_that_write(q::V, y::V) = begin
    x = y .* 2
    each = plate(y) do v
        put_one(x, v) + v
    end
    lp = (sum(each) + sum(x)) * q[1]
end
@kernel cells_that_read(q::V, y::V) = begin
    x = y .* 2
    each = plate(y) do v
        only_reads(x, v)
    end
    lp = (sum(each) + sum(x)) * q[1]
end
@kernel cells_of_cells_that_write(q::V, y::V, x::V) = begin
    each = plate(y) do v
        inner = plate(x) do w
            put_one(x, v) + w
        end
        sum(inner)
    end
    lp = sum(each) * q[1]
end
@kernel cells_of_cells_that_read(q::V, y::V, x::V) = begin
    each = plate(y) do v
        inner = plate(x) do w
            only_reads(x, v) + w
        end
        sum(inner)
    end
    lp = sum(each) * q[1]
end
@kernel writes_in_an_outer_loop(q::V, y::V) = begin
    lp = begin
        x = q .* 2
        t = 0 * q[1]
        for i in eachindex(y)
            t += put(x, q, y[i])
        end
        sum(x) * q[1] + t
    end
end
const OWN_WRITES = (own_array_back = :(sum(fills_its_own(q, y[1]))), own_copy = :(into_a_copy(x, q[2] * y[1])), only_read = :(only_reads(x, q[2] * y[1])),
    data_in_order = :(smallest(y) * q[2]))
for (name, call) in pairs(OWN_WRITES)
    @eval @kernel $name(q::V, y::V) = begin
        lp = begin
            x = q .* 2
            t = $call
            sum(x) * q[1] + t
        end
    end
end
