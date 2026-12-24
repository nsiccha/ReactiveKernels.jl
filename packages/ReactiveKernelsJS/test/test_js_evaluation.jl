module TestJSEvaluation

# Julia computes every operand of a call, in order, before the call.
# JavaScript's `? :`, `&&`, `||` and `??` compute an operand only where it is
# needed, and `js_source` wrote an operand read once where it is read: an error
# the operand raises in Julia was lost where that code did not run, and a value
# read after a later store or assignment was the later one. Each module here
# runs in Node against the native kernel, which gives the value or the error.

using ReactiveKernels
import ReactiveKernelsJS
using Test

const NODE = ReactiveKernelsJS.default_node() !== nothing
const V, M = Vector{Float64}, Matrix{Float64}

checked(x) = x < 0 ? throw(ArgumentError("negative")) : 2x
drops_log(x) = (log(x); x + 1)
drops_checked(x) = (checked(x); x + 1)
drops_index(v, i) = (v[i]; 1.0)
drops_type_test(x) = (log(x) isa Float64; x + 1)
drops_zero(x) = zero(log(x)) + 1
drops_element(x) = (log(x), 2.0)[2]
drops_field(x) = (a = log(x), b = 2.0).b
function drops_named(x)
    r = (a = log(x), b = 2.0)
    r.b
end
function drops_in_branch(x, y)
    t = (log(x), y)
    y > 0 ? y : t[1]
end
default_of(a, b) = something(a > 0 ? a : nothing, log(b))
any_of(x) = any((x > 0, sqrt(x) < 1)) ? 1.0 : 2.0
all_of(x) = all((x < 0, sqrt(x) < 1)) ? 1.0 : 2.0
# The first error is the index's, the second the logarithm's.
function in_order(v, i, x)
    a = v[i]
    b = log(x)
    b + a
end
reads_none(f, x) = 1.0
calls(x, y) = ((a, b) -> b > 0 ? b : a)(log(x), y)

@kernel eval_ifelse(x::Float64) = begin y = ifelse(x > 0, log(x), 0.0) end
@kernel eval_ifelse_last(x::Float64) = begin y = ifelse(x > 0, 1.0, sqrt(x)) end
@kernel eval_ifelse_inner(x::Float64) = begin y = ifelse(x > 0, 1 + 2 * log(x), 0.0) end
@kernel eval_ifelse_div(a::Int, b::Int) = begin y = ifelse(b != 0, div(a, b), 0) end
@kernel eval_ifelse_index(v::V, i::Int) = begin y = ifelse(i <= length(v), v[i], 0.0) end
@kernel eval_ifelse_helper(x::Float64) = begin y = ifelse(x > 0, checked(x), 0.0) end
@kernel eval_ifelse_int(x::Float64) = begin y = ifelse(isinteger(x), Int(x), 0) end
@kernel eval_ifelse_power(x::Float64, p::Float64) = begin y = ifelse(x > 0, x^p, 0.0) end
@kernel eval_ifelse_max(x::V) = begin y = ifelse(isempty(x), 0.0, maximum(x)) end
@kernel eval_ifelse_dotted(x::V) = begin y = ifelse.(x .> 0, log.(x), 0.0) end
@kernel eval_ifelse_plate(x::V) = begin
    y = plate(x) do v
        ifelse(v > 0, log(v), 0.0)
    end
end
@kernel eval_and(x::Float64) = begin y = (x > 0) & (sqrt(x) < 2) end
@kernel eval_or(x::Float64) = begin y = (x < 0) | (sqrt(x) < 2) end
@kernel eval_and_dotted(x::V) = begin y = (x .> 0) .& (sqrt.(x) .< 2) end
@kernel eval_something(a::Float64, b::Float64) = begin y = default_of(a, b) end
@kernel eval_any(x::Float64) = begin y = any_of(x) end
@kernel eval_all(x::Float64) = begin y = all_of(x) end
@kernel eval_empty(x::V, s::Float64) = begin y = x .+ sqrt(s) end
@kernel eval_empty_matrix(x::M, s::Float64) = begin y = x .+ sqrt(s) end
@kernel eval_empty_times(x::V, s::Float64) = begin y = x * sqrt(s) end
@kernel eval_drops_log(x::Float64) = begin y = drops_log(x) end
@kernel eval_drops_checked(x::Float64) = begin y = drops_checked(x) end
@kernel eval_drops_index(v::V, i::Int) = begin y = drops_index(v, i) end
@kernel eval_drops_type_test(x::Float64) = begin y = drops_type_test(x) end
@kernel eval_drops_zero(x::Float64) = begin y = drops_zero(x) end
@kernel eval_drops_element(x::Float64) = begin y = drops_element(x) end
@kernel eval_drops_field(x::Float64) = begin y = drops_field(x) end
@kernel eval_drops_named(x::Float64) = begin y = drops_named(x) end
@kernel eval_drops_in_branch(x::Float64, z::Float64) = begin y = drops_in_branch(x, z) end
@kernel eval_in_order(v::V, i::Int, x::Float64) = begin y = in_order(v, i, x) end
@kernel eval_calls(x::Float64, z::Float64) = begin y = calls(x, z) end
# Julia calls the cell, the step and the comprehension's function on no entry
# of an empty vector, so these raise nothing there.
@kernel eval_plate(x::V, s::Float64) = begin
    y = plate(x) do v
        v * log(s)
    end
end
@kernel eval_scan(x::V, s::Float64) = begin
    y = scan(x; init = 0.0) do c, v
        z = c * log(s) + v
        (z, z)
    end
end
@kernel eval_comprehension(x::V, s::Float64) = begin y = [v * log(s) for v in x] end

# (name, kernel, inputs with an error in Julia, inputs without one)
const ERRORS = [
    (:eval_ifelse, eval_ifelse, [(-1.0,)], [(2.0,)]),
    (:eval_ifelse_last, eval_ifelse_last, [(-1.0,)], [(2.0,)]),
    (:eval_ifelse_inner, eval_ifelse_inner, [(-1.0,)], [(2.0,)]),
    (:eval_ifelse_div, eval_ifelse_div, [(1, 0)], [(7, 2)]),
    (:eval_ifelse_index, eval_ifelse_index, [([1.0], 2)], [([1.0], 1)]),
    (:eval_ifelse_helper, eval_ifelse_helper, [(-1.0,)], [(2.0,)]),
    (:eval_ifelse_int, eval_ifelse_int, [(1.5,)], [(2.0,)]),
    (:eval_ifelse_power, eval_ifelse_power, [(-1.0, 0.5)], [(2.0, 0.5)]),
    (:eval_ifelse_max, eval_ifelse_max, [(Float64[],)], [([1.0, 3.0],)]),
    (:eval_ifelse_dotted, eval_ifelse_dotted, [([1.0, -1.0],)], [([1.0, 2.0],), (Float64[],)]),
    (:eval_ifelse_plate, eval_ifelse_plate, [([1.0, -1.0],)], [([1.0, 2.0],), (Float64[],)]),
    (:eval_and, eval_and, [(-1.0,)], [(2.0,), (9.0,)]),
    (:eval_or, eval_or, [(-1.0,)], [(2.0,), (9.0,)]),
    (:eval_and_dotted, eval_and_dotted, [([1.0, -1.0],)], [([1.0, 9.0],)]),
    (:eval_something, eval_something, [(1.0, -1.0)], [(1.0, 2.0), (-1.0, 2.0)]),
    (:eval_any, eval_any, [(-1.0,)], [(0.5,), (0.0,)]),
    (:eval_all, eval_all, [(-1.0,)], [(0.5,)]),
    (:eval_empty, eval_empty, [(Float64[], -1.0), ([1.0], -1.0)], [(Float64[], 4.0), ([1.0], 4.0)]),
    (:eval_empty_matrix, eval_empty_matrix, [(zeros(0, 2), -1.0)], [(zeros(0, 2), 4.0), ([1.0 2.0], 4.0)]),
    (:eval_empty_times, eval_empty_times, [(Float64[], -1.0)], [([1.0], 4.0)]),
    (:eval_drops_log, eval_drops_log, [(-1.0,)], [(2.0,)]),
    (:eval_drops_checked, eval_drops_checked, [(-1.0,)], [(2.0,)]),
    (:eval_drops_index, eval_drops_index, [([1.0], 3)], [([1.0], 1)]),
    (:eval_drops_type_test, eval_drops_type_test, [(-1.0,)], [(2.0,)]),
    (:eval_drops_zero, eval_drops_zero, [(-1.0,)], [(2.0,)]),
    (:eval_drops_element, eval_drops_element, [(-1.0,)], [(2.0,)]),
    (:eval_drops_field, eval_drops_field, [(-1.0,)], [(2.0,)]),
    (:eval_drops_named, eval_drops_named, [(-1.0,)], [(2.0,)]),
    (:eval_drops_in_branch, eval_drops_in_branch, [(-1.0, 1.0)], [(2.0, 1.0), (2.0, -1.0)]),
    (:eval_in_order, eval_in_order, [([1.0], 2, -1.0), ([1.0], 1, -1.0)], [([1.0], 1, 2.0)]),
    (:eval_calls, eval_calls, [(-1.0, 1.0)], [(2.0, 1.0), (2.0, -1.0)]),
    (:eval_plate, eval_plate, [([1.0], -1.0)], [(Float64[], -1.0), ([1.0], 2.0)]),
    (:eval_scan, eval_scan, [([1.0], -1.0)], [(Float64[], -1.0), ([1.0, 2.0], 2.0)]),
    (:eval_comprehension, eval_comprehension, [([1.0], -1.0)], [(Float64[], -1.0), ([1.0], 2.0)]),
]

# A tuple, a closure and a view hold the values they were built from.
function tuple_then_assign(x)
    i = x
    t = (i, 2.0)
    i = i + 5
    t[1] + 10 * i
end
function tuple_then_store(v)
    x = copy(v)
    t = (x[1], x[2])
    x[1] = t[2]
    x[2] = t[1]
    x
end
function tuple_in_loop(v)
    a, b = 0.0, 1.0
    for e in v
        t = (b, a + e * b)
        a = t[1]
        b = t[2]
    end
    a + 10 * b
end
function range_then_assign(n)
    m = n
    r = 1:m
    m = m + 3
    length(r) + 100 * m
end
function predicate_then_assign(v, c)
    d = c
    p = <(d)
    d = d + 10
    count(p, v) + 100 * d
end
function view_then_assign(v)
    x = v
    w = view(x, 1:2)
    x = 2 .* v
    sum(w) + 100 * sum(x)
end
# The function gets the entry read before its own store into the same vector.
function entry_then_store(v)
    w = copy(v)
    map(e -> (w[1] = 10.0; w[2] = 20.0; e), w)
end
@kernel held_tuple(x::Float64) = begin y = tuple_then_assign(x) end
@kernel held_entries(v::V) = begin y = tuple_then_store(v) end
@kernel held_in_loop(v::V) = begin y = tuple_in_loop(v) end
@kernel held_range(n::Int) = begin y = range_then_assign(n) end
@kernel held_predicate(v::V, c::Float64) = begin y = predicate_then_assign(v, c) end
@kernel held_view(v::V) = begin y = view_then_assign(v) end
@kernel held_entry(v::V) = begin y = entry_then_store(v) end
const HELD = [
    (:held_tuple, held_tuple, [(1.0,)]),
    (:held_entries, held_entries, [([1.0, 2.0],)]),
    (:held_in_loop, held_in_loop, [([1.0, 2.0, 3.0],), (Float64[],)]),
    (:held_range, held_range, [(4,)]),
    (:held_predicate, held_predicate, [([1.0, 5.0, 12.0], 4.0)]),
    (:held_view, held_view, [([1.0, 2.0, 3.0],)]),
    (:held_entry, held_entry, [([1.0, 2.0],)]),
]

function julia_error(f, args)
    try
        f(args...)
    catch e
        return string(nameof(typeof(e)))
    end
    nothing
end

agree(a, b) = typeof(a) == typeof(b) && isapprox(a, b; rtol = 1e-14)

@testset "js_source computes what Julia computes, in its order" begin
    source(k, name) = ReactiveKernels.js_source(k; want = :y, name)
    body(text, name) = text[findfirst("function $name(", text)[1]:end]

    if NODE
        @testset "errors: $name" for (name, k, raising, fine) in ERRORS
            native = prepare(k; want = :y)
            for (args, r) in zip(raising, ReactiveKernels.js_run(source(k, name), name, raising))
                @test julia_error(native, args) !== nothing
                @test r.julia_error && r.error == julia_error(native, args)
            end
            for (args, r) in zip(fine, ReactiveKernels.js_run(source(k, name), name, fine))
                @test r.error === nothing && agree(r.value, native(args...))
            end
        end
        @testset "values: $name" for (name, k, inputs) in HELD
            native = prepare(k; want = :y)
            for (args, r) in zip(inputs, ReactiveKernels.js_run(source(k, name), name, inputs))
                @test r.error === nothing && agree(r.value, native(args...))
            end
        end
    else
        @test_skip "no node on the PATH"
    end

    @testset "code that cannot raise stays in its branch" begin
        @kernel stays(x::Float64) = begin y = ifelse(x > 0, exp(x) + 1, cosh(x)) end
        @test occursin("x > 0 ? Math.exp(x) + 1 : Math.cosh(x)", body(source(stays, :stays), :stays))
    end
end

end
