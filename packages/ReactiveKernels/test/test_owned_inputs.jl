# A native kernel does not write into the arrays it is given, also where a
# function it calls writes into its argument, and each recipe reads its inputs as
# they were computed, whatever the order of the statements.
module OwnedInputs

using Test
using ReactiveKernels
using ReactiveKernels.Procedures
import LinearAlgebra
using LinearAlgebra: Symmetric, cholesky, lowrankupdate!, mul!
using Random: MersenneTwister, rand!, randn!
using SparseArrays: SparseMatrixCSC, nonzeros, sparse
using Statistics: quantile!
using DifferentiationInterface: AutoEnzyme
import Enzyme
import MutatingFunctions

const V = Vector{Float64}

@traceable function bump(x, v)
    x[1] = x[1] + v
    sum(x)
end
@traceable function doubled!(x)
    for i in eachindex(x)
        x[i] = 2.0 * x[i]
    end
    x
end
@traceable outer(x) = bump(x, 100.0) + 1.0
@traceable function through_view(x)
    part = view(x, 2:3)
    part .= 0.0
    sum(x)
end
@traceable function own_copy_first(x)
    x = copy(x)
    x[1] = 0.0
    sum(x)
end
@traceable function reads_only(x)
    y = similar(x)
    for i in eachindex(x)
        y[i] = x[i]
    end
    y[1] = 0.0
    sum(y)
end
struct Holder
    x::V
    n::Int
end
@traceable function bump_field(r)
    r.x[1] = r.x[1] + 100.0
    sum(r.x)
end
undeclared!(x) = (x[1] += 100.0; sum(x))
# `@kernel` refuses a statement that spells out a write into an input, so here
# functions do it whose names do not say so.
@traceable doubles(x) = doubled!(x)
@traceable sorts(x) = sort!(x)
@traceable calls_undeclared(x) = undeclared!(x)
@traceable function doubles_and_sums(x)
    for i in eachindex(x)
        x[i] = 2.0 * x[i]
    end
    sum(x)
end

# Every input is as it was, on two calls, and the calls agree with `expected`.
function keeps(k, expected, inputs...)
    before = deepcopy(inputs)
    first_result = deepcopy(k(inputs...))
    second_result = deepcopy(k(inputs...))
    all(((a, b),) -> _same(a, b), zip(inputs, before)) && first_result == expected &&
        second_result == expected
end
_same(a, b) = a == b
_same(a::Holder, b::Holder) = a.x == b.x && a.n == b.n
_same(a::NamedTuple, b::NamedTuple) = a == b

# Called with the arguments themselves: a list of them would be allocated too.
warm_bytes(k, a) = (k(a); k(a); @allocated k(a))
warm_bytes(k, a, b) = (k(a, b); k(a, b); @allocated k(a, b))
const FORMS = (("prepare", prepare), ("prepare_nonallocating", prepare_nonallocating))

@kernel helper(x::V) = begin
    s::Float64 = bump(x, 100.0)
    t::Float64 = sum(x)
    return s, t
end
@kernel read_first(x::V) = begin
    t::Float64 = sum(x)
    s::Float64 = bump(x, 100.0)
    return s, t
end
@kernel nested(x::V) = begin
    s::Float64 = outer(x)
    t::Float64 = sum(x)
    return s, t
end
@kernel returned(x::V) = begin
    y::V = doubles(x)
    s::Float64 = sum(y) + sum(x)
end
@kernel viewed(x::V) = begin
    s::Float64 = through_view(x)
    t::Float64 = sum(x)
    return s, t
end
@kernel sorted(x::V) = begin
    y::V = sorts(x)
    s::Float64 = y[1] * 100.0 + x[1]
end
@kernel by_name(x::V) = begin
    s::Float64 = calls_undeclared(x)
    t::Float64 = sum(x)
    return s, t
end
@kernel own_text(x::V) = begin
    s::Float64 = doubles_and_sums(x)
    t::Float64 = sum(x)
    return s, t
end
@kernel field(r::Holder) = begin
    s::Float64 = bump_field(r)
    t::Float64 = sum(r.x)
    return s, t
end
@kernel computed(x::V) = begin
    c::V = 2.0 .* x
    s::Float64 = bump(c, 100.0)
    t::Float64 = sum(c)
    return s, t
end

@kernel cell_sum(x::V, v::V) = begin
    y::V = plate(v, Ref(x)) do vi, xs
        bump(xs, vi)
    end
    s::Float64 = sum(y)
end
# For the reverse derivatives.
@traceable function squares!(x)
    for i in eachindex(x)
        x[i] = x[i] * x[i]
    end
    sum(x)
end
@traceable squares_of(x) = squares!(x)
@kernel squares_and_sum(x::V) = begin
    s::Float64 = squares_of(x)
    t::Float64 = s + sum(x)
end
const squares_slope = ad_value_and_gradient_kernel(squares_and_sum, AutoEnzyme(); active = :x, want = :t)
const cells_slope = ad_value_and_gradient_kernel(cell_sum, AutoEnzyme(); active = :x, want = :s)
@kernel squares_step(x::V) = begin
    value, slope = squares_slope(x)
end
@kernel cells_step(x::V, v::V) = begin
    value, slope = cells_slope(x, v)
end

# A graph that gives a value with its derivative, called as a function.
@kernel ruled(x::V, y_bar::Float64) = begin
    y::Float64 = squares_of(x)
    x_bar::V = 2 * y_bar .* doubles(x) ./ 2
    return y, x_bar
end
const squares_rule = derivative_rule(ruled; primal = :y, covector = :y_bar, cotangents = (x = :x_bar,), name = :squares)
@kernel calls_rule(x::V) = begin
    s::Float64 = squares_rule(x) + sum(x)
end
@kernel cells_rule(x::V, v::V) = begin
    y::V = plate(v, Ref(x)) do vi, xs
        vi * squares_rule(xs)
    end
end
const rule_slope = ad_value_and_gradient_kernel(calls_rule, AutoEnzyme(); active = :x, want = :s)
@kernel rule_step(x::V) = begin
    value, slope = rule_slope(x)
end

# For a procedure's mapped call.
@traceable row_total(v, w) = (w[1] = w[1] + v[1]; sum(w))
@traceable raised(x, by) = (x[1] = x[1] + by; sum(x))
# One that writes only when called with one argument, and one of a list of arrays.
@traceable touched(x) = (x[1] = 0.0; sum(x))
@traceable touched(x, y) = sum(x) + y
@traceable clears_row(rows) = (rows[1][1] = 0.0; sum(rows[1]))
@traceable all_rows(rows) = sum(rows[1]) + sum(rows[2])
@traceable row_stats(v, w) = (w[1] = w[1] + v[1]; (sum(v), sum(w)))

# Of the other argument alone, with the written array bound or given.
@traceable bump_times(x, v) = (x[1] = x[1] + v; x[1] * sum(x))
@traceable bumped(x, v) = (x[1] = x[1] + v; x)
@kernel bump_value(x::V, v::Float64) = begin
    s::Float64 = bump_times(x, v)
end
@kernel bump_result(x::V, v::Float64) = begin
    y::V = bumped(x, v)
    s::Float64 = y[1] * sum(y)
end
@kernel bump_copy(x::V, v::Float64) = begin
    y::V = copy(x)
    s::Float64 = bump_times(y, v)
end
@kernel bump_made(x::V, v::Float64) = begin
    s::Float64 = bump_times(x .* 1.0, v)
end
slope_bytes(d, x, v) = (ad_value_and_gradient(d, x, v); @allocated ad_value_and_gradient(d, x, v))

# The ways a call may reach a function that writes, one kernel each.
@traceable bump_by(x, v = 1.0) = (x[1] = x[1] + v; sum(x))
@traceable add_into(v; into) = (into[1] += v; sum(into))
@traceable add_options(v; options...) = add_into(v; options...)
@traceable add_apart((x, w), v) = (x[1] = x[1] + v; sum(x) + w)
@traceable calls_default(x; f = y -> (y[1] = 0.0; sum(y))) = f(x)
@traceable first_of_two(p, s) = (p[1][1] = p[1][1] + 1.0; sum(p[1]) + s)
@traceable sparse_bump(m, v) = (nonzeros(m)[1] += v; sum(m))
@traceable of_record(r, v) = (r.x[1] = r.x[1] + v; sum(r.x))
@kernel by_default(x::V) = begin
    s::Float64 = bump_by(x)
end
@kernel by_keyword(x::V) = begin
    s::Float64 = add_into(1.0; into = x)
end
@kernel by_options(x::V) = begin
    s::Float64 = add_options(1.0; into = x)
end
@kernel by_parts(x::V) = begin
    s::Float64 = add_apart((x, 1.0), 1.0)
end
@kernel by_called_default(x::V) = begin
    s::Float64 = calls_default(x)
end
@kernel by_pipe(x::V) = begin
    y::V = x |> sort!
end
@kernel by_latest(x::V) = begin
    s::Float64 = Base.invokelatest(bump, x, 1.0)
end
@kernel by_alias(x::V) = begin
    s::Float64 = begin
        g = bump
        g(x, 1.0)
    end
end
@kernel by_choice(x::V) = begin
    s::Float64 = begin
        g = x[1] > 0 ? bump : (a, b) -> b
        g(x, 1.0)
    end
end
@kernel by_entry(x::V) = begin
    s::Float64 = begin
        fs = (y -> (y[1] = 0.0; sum(y)),)
        fs[1](x)
    end
end
@traceable function names_a_field(x)
    nt = (x = sum(x), n = 1)
    x[1] = 0.0
    nt.x + sum(x)
end
@kernel by_field_name(x::V) = begin s::Float64 = names_a_field(x) end
@traceable function adds_by_keyword(x)
    add!(y; by = 1.0) = (y[1] += by; sum(y))
    add!(x; by = 2.0)
end
@kernel by_local_keyword(x::V) = begin s::Float64 = adds_by_keyword(x) end
@kernel by_second(x::V) = begin
    y::V = quantile!(zeros(1), x, [0.5])
end
# A kernel called where it is no statement of its own. Its second step reads the
# input as it was too.
@kernel child(x::V) = begin
    a::Float64 = bump(x, 100.0)
    b::Float64 = sum(x)
    c::Float64 = a + b
end
@kernel one_step(x::V) = begin
    s::Float64 = bump(x, 100.0)
end
@kernel one_step_in_branch(x::V) = begin
    s::Float64 = x[1] > 0 ? one_step(x) + sum(x) : 0.0
end
@kernel child_in_branch(x::V) = begin
    s::Float64 = x[1] > 0 ? child(x) : 0.0
end
@kernel child_in_generator(x::V) = begin
    s::Float64 = sum(child(x) + xi for xi in x)
end
@kernel child_twice_deep(x::V) = begin
    s::Float64 = sum(child_in_generator(x) for _ in 1:2)
end
@kernel child_on_local(x::V) = begin
    s::Float64 = begin
        y = 2.0 .* x
        t = x[1] > 0 ? child(y) : 0.0
        t + sum(y)
    end
end
# A function by a field, an entry, or as a part of another one.
const HELPERS = (; write = bump)
const WRITERS = (max, bump)
@kernel by_constant_field(x::V) = begin
    s::Float64 = HELPERS.write(x, 1.0)
end
@kernel by_constant_entry(x::V) = begin
    s::Float64 = WRITERS[2](x, 1.0)
end
@kernel by_fixed(x::V) = begin
    s::Float64 = Base.Fix2(bump, 1.0)(x)
end
@kernel by_composition(x::V) = begin
    y::V = (identity ∘ sort!)(x)
end
@kernel by_input(x::V, f::typeof(bump)) = begin
    s::Float64 = f(x, 1.0)
end
# Local functions: one of two, with type parameters and a result type.
@traceable function picked_local(x)
    if x[1] > 0
        h = y -> (y[1] = 0.0; sum(y))
    else
        h = y -> sum(y)
    end
    h(x)
end
@traceable function typed_locals(x)
    f(y::T) where {T} = (y[1] += 1.0; sum(y))
    g(y)::Float64 = (y[1] += 1.0; sum(y))
    f(x) + g(x)
end
@kernel by_picked_local(x::V) = begin
    s::Float64 = picked_local(x)
end
@kernel by_typed_locals(x::V) = begin
    s::Float64 = typed_locals(x)
end
# Arrays that share the input's memory, and stores in unusual places.
@traceable first_row(x) = (rows = Vector{Float64}[x, x]; rows[1][1] = 0.0; sum(x))
@traceable loop_store(x) = (for x[1] in (4.0, 0.0); end; sum(x))
@kernel by_literal(x::V) = begin
    s::Float64 = first_row(x)
end
@kernel by_loop(x::V) = begin
    s::Float64 = loop_store(x)
end
@kernel by_row(x::V) = begin
    m::Matrix{Float64} = permutedims(x)
    s::Float64 = bump(m, 100.0) + sum(x)
end
# With no count, repeat returns its input. Exercise both a local name in
# a helper and a separate producer whose only consumer writes to the array.
@traceable zero_repeated(x) = (y = repeat(x); y[1] = 0.0; sum(y))
@traceable zero_outer(x, n) = (y = repeat(x; outer = n); y[1] = 0.0; sum(y) + sum(x))
@traceable zero_options(x, o) = (y = repeat(x; outer = 2, o...); y[1] = 0.0; sum(y) + sum(x))
@traceable zero_splat(x, k) = (y = repeat(x, k...); y[1] = 0.0; sum(y) + sum(x))
@traceable write_repeated(x, v) = (y = repeat(x); y[1] = v; sum(y))
@kernel repeated_input(x::V) = s::Float64 = zero_repeated(x)
@kernel repeated_matrix(x::Matrix{Float64}) = s::Float64 = zero_repeated(x)
@kernel repeated_outer(x::V, n) = s::Float64 = zero_outer(x, n)
@kernel repeated_options(x::V, o) = s::Float64 = zero_options(x, o)
@kernel repeated_splat(x::V, k) = s::Float64 = zero_splat(x, k)
@kernel repeated_step(x::V) = begin
    y::V = repeat(x)
    s::Float64 = bump(y, 1.0)
end
@kernel repeated_keyword(x::V) = begin
    y::V = repeat(x; outer = nothing)
    s::Float64 = bump(y, 1.0)
end
@kernel repeated_args(x::V, k) = begin
    y::V = repeat(x, k...)
    s::Float64 = bump(y, 1.0)
end
@kernel repeated_cell(x::V, v::V) = begin
    s::V = plate(v, Ref(x)) do vi, xs
        write_repeated(xs, vi)
    end
end
@traceable replaces_large(x) = replace!(v -> v > 2 ? 0.0 : v, x)
@kernel by_function_first(x::V) = begin y::V = replaces_large(x) end
# Several rows by one index, a macro that stands for a store, an array that only
# some statements of a `try` name, a pointer, and two names for one container.
@traceable function clear_rows(rows, idx)
    for r in rows[idx]
        r[1] = 0.0
    end
    sum(sum, rows)
end
macro clear_first(x)
    esc(:($x[1] = 0.0))
end
@traceable by_macro(x) = (@clear_first(x); sum(x))
@traceable function by_columns(x)
    for c in eachcol(reshape(x, 1, :))
        c[1] = 0.0
    end
    sum(x)
end
@traceable function in_try(x)
    y = copy(x)
    try
        y = x
        sum(x) > 0 && error("stop")
        y = copy(x)
    catch
    end
    y[1] = 0.0
    sum(y)
end
@traceable by_pointer(x) = (GC.@preserve x unsafe_store!(pointer(x), 0.0); sum(x))
@traceable by_offset(x) = (GC.@preserve x unsafe_store!(pointer(x) + sizeof(Float64), 0.0); sum(x))
@traceable by_moved_pointer(x) = (GC.@preserve x begin p = pointer(x); p += sizeof(Float64); unsafe_store!(p, 0.0) end; sum(x))
@traceable by_bytes(x) = (GC.@preserve x begin p = convert(Ptr{UInt8}, pointer(x)); unsafe_store!(p + 15, 0x00) end; sum(x))
@traceable function by_maybe(x)
    g = nothing
    if length(x) > 2
        g = zero_first
    end
    g === nothing || g(x)
    sum(x)
end
@traceable by_pointer_type(x) = (GC.@preserve x begin p = Ptr{UInt8}(pointer(x)); unsafe_store!(p + 15, 0x00) end; sum(x))
@traceable applied_to(g, x) = (g(x); sum(x))
@traceable function by_maybe_passed(x)
    g = nothing
    if length(x) > 2
        g = zero_first
    end
    g === nothing || applied_to(g, x)
    sum(x)
end
raised_by_one(v) = v + 1.0
@traceable function by_maybe_replaced(x)
    h = nothing
    if length(x) > 2
        h = raised_by_one
    end
    h === nothing || replace!(h, x)
    sum(x)
end
@traceable pick_other(v, x) = x
@traceable by_broadcast_over_number(x) = (y = broadcast(pick_other, 1, Ref(x)); y[1] = 0.0; sum(x))
@traceable by_map_over_number(x) = (y = map(_ -> x, 1); y[1] = 0.0; sum(x))
@traceable by_map_over_entry(x) = (y = map(_ -> x, x[1]); y[1] = 0.0; sum(x))
# Calls that give an argument itself, which is no storage to keep.
@traceable broadcast_over_number(x, i) = (y = broadcast(pick_other, i, Ref(x)); sum(y))
@traceable function dots_over_numbers(x, i)
    s = 0.0
    for k in 1:2
        y = pick_other.(k, Ref(x))
        s += sum(y)
    end
    s / 2
end
@traceable map_over_number(x, i) = (y = map(_ -> x, i); sum(y))
@traceable zero_first(v) = (v[1] = 0.0; v)
@traceable function by_late_name(x)
    g = zero_first
    a = b = c = d = e = f = zeros(3)
    for _ in 1:8
        f, e, d, c, b, a = e, d, c, b, a, x
        g(f)
    end
    sum(x)
end
@traceable by_list_key(x) = (d = Dict([1, 2] => x); d[[1, 2]][1] = 0.0; sum(x))
@traceable store_into(v; out) = (out[1] = v; v)
@traceable by_dotted_keyword(x) = (store_into.([0.0]; out = x); sum(x))
@traceable function two_do_names(x)
    a = map(1:1) do _
        zeros(1)
    end
    b = a
    b[1] = x
    a[1][1] = 0.0
    sum(x)
end
@traceable function two_names(x)
    a = V[]
    b = a
    push!(b, x)
    a[1][1] = 0.0
    sum(x)
end
@traceable function nine_names(x, n)
    a = b = c = d = e = f = g = h = i = j = zeros(n)
    for _ in 1:12
        j, i, h, g, f, e, d, c, b, a = i, h, g, f, e, d, c, b, a, x
    end
    j[1] = 0.0
    sum(x)
end
@kernel by_rows(rows::Vector{V}, idx) = begin
    s::Float64 = clear_rows(rows, idx)
end
@kernel by_dotted_entry(rows::Vector{V}, i::Int) = begin
    y::V = getindex.(Ref(rows), i)
    s::Float64 = bump(y, 100.0)
end
@kernel by_each_column(x::V) = begin
    s::Float64 = by_columns(x)
end
@kernel by_macro_call(x::V) = begin
    s::Float64 = by_macro(x)
end
@kernel by_try(x::V) = begin
    s::Float64 = in_try(x)
end
@kernel by_memory(x::V) = begin
    s::Float64 = by_pointer(x)
end
@kernel by_shifted_memory(x::V) = begin
    s::Float64 = by_offset(x)
end
@kernel by_undeclared_memory(x) = begin
    s::Float64 = by_offset(x)
end
@kernel by_moved_memory(x) = begin
    s::Float64 = by_moved_pointer(x)
end
@kernel by_converted_memory(x) = begin
    s::Float64 = by_bytes(x)
end
@kernel by_optional_function(x::V) = begin
    s::Float64 = by_maybe(x)
end
@kernel by_passed_function(x::V) = begin
    s::Float64 = by_maybe_passed(x)
end
@kernel by_maybe_function(x::V) = begin
    s::Float64 = by_maybe_replaced(x)
end
@kernel by_made_pointer(x) = begin
    s::Float64 = by_pointer_type(x)
end
@kernel by_entry_mapped(x) = begin
    s::Float64 = by_map_over_entry(x)
end
@kernel by_number_broadcast(x::V) = begin
    s::Float64 = by_broadcast_over_number(x)
end
@kernel by_number_mapped(x::V) = begin
    s::Float64 = by_map_over_number(x)
end
@kernel by_long_chain(x::V) = begin
    s::Float64 = by_late_name(x)
end
@kernel by_dictionary(x::V) = begin
    s::Float64 = by_list_key(x)
end
@kernel by_keyword_of_dotted(x::V) = begin
    s::Float64 = by_dotted_keyword(x)
end
@kernel by_two_names(x::V) = begin
    s::Float64 = two_names(x)
end
@kernel by_two_do_names(x::V) = begin
    s::Float64 = two_do_names(x)
end
@kernel by_nine_names(x::V) = begin
    s::Float64 = nine_names(x, 3)
end
# Random numbers from a typed collection into an array of unknown type.
@traceable draws_from(x, w) = sum(rand!(MersenneTwister(1), x, w))
@traceable draws_in(rng, z) = randn!(rng, z)
@kernel by_untyped_first(x, w::V) = begin s::Float64 = draws_from(x, w) end
# Definitions that differ in their type parameters alone, and one that calls
# itself with a longer tuple each time.
@traceable stored(x::T, v = 1.0) where {T<:Vector} = (x[1] = v; sum(x))
@traceable stored(x::T, v = 1.0) where {T<:Matrix} = sum(x)
@traceable cleared(x, seen, n) = n == 0 ? sum(x) : (x[n] = 0.0; cleared(x, (n, seen), n - 1))
@kernel by_stored(x::V) = begin
    s::Float64 = stored(x)
end
@kernel by_recursion(x::V) = begin
    s::Float64 = cleared(x, (), 2)
end
# Functions that a definition holds from the `let` around it. What the module calls
# `in_scope` only reads, and it has no `only_here`.
in_scope(x, v) = sum(x) + v
let only_reads = in_scope, in_scope = bump, only_here = bump, pair = (bump, 1.0)
    global held_by_name, held_here, held_in_pair, held_in_default, held_as_default, held_apart, held_reader
    @traceable held_by_name(x, v = 1.0) = in_scope(x, v)
    @traceable held_here(x, v = 1.0) = only_here(x, v)
    @traceable held_in_pair(x, v = pair[2]) = pair[1](x, v)
    @traceable held_in_default(x, s = only_here(x, 1.0)) = s
    @traceable held_as_default(x, in_scope = in_scope) = in_scope(x, 1.0)
    @traceable held_apart((x, v)) = in_scope(x, v)
    @traceable held_reader(x, v = 1.0) = only_reads(x, v)
end
# One whose name alone says that it writes, one that a type parameter hides, one named like
# an operator, and one that only the code of a macro names.
unrecorded_bump(x, v) = (x[1] = x[1] + v; sum(x))
macro calls_only_here()
    esc(:(only_here(x, v)))
end
macro calls_it_in_a_default()
    esc(:(only_here(x, 1.0)))
end
@traceable reads_by_name!(x, v) = sum(x) + v
let act! = unrecorded_bump, g = sum, .. = bump, only_here = bump, reads_by_name! = (x, v) -> unrecorded_bump(x, v)
    global held_by_bang, held_by_parameter, held_by_dots, held_by_macro, held_by_same_name, held_by_default_macro
    @traceable held_by_same_name(x, v = 1.0) = reads_by_name!(x, v)
    @traceable held_by_default_macro(x, v = @calls_it_in_a_default()) = v
    @traceable held_by_bang(x, v = 1.0) = act!(x, v)
    @traceable held_by_parameter(x, ::Val{g} = Val(bump), v = 1.0) where {g} = g(x, v)
    @traceable held_by_dots(x, v = 1.0) = x .. v
    @traceable held_by_macro(x, v = 1.0) = @calls_only_here()
end
@traceable in_scope_recorded(x, v) = sum(x) + v
let reads! = in_scope_recorded, set! = copyto!
    global held_recorded_bang, held_copyto
    @traceable held_recorded_bang(x, v = 1.0) = reads!(x, v)
    @traceable held_copyto(x, v = 1.0) = (y = similar(x); set!(y, x); sum(y) + v)
end
@kernel by_held_name(x::V) = begin
    s::Float64 = held_by_name(x)
end
@kernel by_held_here(x::V) = begin
    s::Float64 = held_here(x)
end
@kernel by_held_pair(x::V) = begin
    s::Float64 = held_in_pair(x)
end
@kernel by_held_default(x::V) = begin
    s::Float64 = held_in_default(x)
end
@kernel by_held_as_default(x::V) = begin
    s::Float64 = held_as_default(x)
end
@kernel by_held_apart(x::V) = begin
    s::Float64 = held_apart((x, 1.0))
end
@kernel by_held_reader(x::V) = begin
    s::Float64 = held_reader(x)
end
@kernel by_held_bang(x::V) = begin
    s::Float64 = held_by_bang(x)
end
@kernel by_held_parameter(x::V) = begin
    s::Float64 = held_by_parameter(x)
end
@kernel by_held_dots(x::V) = begin
    s::Float64 = held_by_dots(x)
end
@kernel by_held_macro(x::V) = begin
    s::Float64 = held_by_macro(x)
end
@kernel by_held_recorded_bang(x::V) = begin
    s::Float64 = held_recorded_bang(x)
end
@kernel by_held_copyto(x::V) = begin
    s::Float64 = held_copyto(x)
end
@kernel by_held_same_name(x::V) = begin
    s::Float64 = held_by_same_name(x)
end
@kernel by_held_default_macro(x::V) = begin
    s::Float64 = held_by_default_macro(x)
end
const REACHED = (
    "a constant's field" => (by_constant_field, 7.0), "a constant's entry" => (by_constant_entry, 7.0),
    "a fixed argument" => (by_fixed, 7.0), "a composition" => (by_composition, [1.0, 2.0, 3.0]),
    "one of two local functions" => (by_picked_local, 3.0), "typed local functions" => (by_typed_locals, 15.0),
    "an array literal" => (by_literal, 3.0), "a loop's variable" => (by_loop, 3.0),
    "the columns of a matrix" => (by_each_column, 0.0),
    "a vector as a row" => (by_row, 112.0), "a function first" => (by_function_first, [0.0, 1.0, 2.0]),
    "a type parameter" => (by_stored, 4.0), "a macro" => (by_macro_call, 3.0), "a `try`" => (by_try, 3.0),
    "a pointer" => (by_memory, 3.0), "a later pointer" => (by_shifted_memory, 5.0),
    "one of an undeclared value" => (by_undeclared_memory, 5.0), "a moved pointer" => (by_moved_memory, 5.0),
    "`broadcast` over a number" => (by_number_broadcast, 3.0), "`map` over a number" => (by_number_mapped, 3.0),
    "or over an entry" => (by_entry_mapped, 3.0), "a function or nothing" => (by_optional_function, 3.0),
    "a pointer to bytes" => (by_converted_memory, 5.0), "or one made so" => (by_made_pointer, 5.0),
    "a function or nothing, for `replace!`" => (by_maybe_function, 9.0),
    "a function or nothing, passed on" => (by_passed_function, 3.0),
    "a name reached late" => (by_long_chain, 3.0),
    "a list as a dictionary's key" => (by_dictionary, 3.0), "a dotted call's keyword" => (by_keyword_of_dotted, 3.0),
    "two names for a container" => (by_two_names, 3.0), "and for one of a `do`" => (by_two_do_names, 3.0),
    "a long chain of names" => (by_nine_names, 3.0),
    "a default" => (by_default, 7.0), "a keyword" => (by_keyword, 7.0),
    "keywords passed on" => (by_options, 7.0), "an argument taken apart" => (by_parts, 8.0),
    "a function as default" => (by_called_default, 3.0), "a pipe" => (by_pipe, [1.0, 2.0, 3.0]),
    "invokelatest" => (by_latest, 7.0), "a second name" => (by_alias, 7.0),
    "one of two functions" => (by_choice, 7.0), "a function in a tuple" => (by_entry, 3.0),
    "a field of the same name" => (by_field_name, 9.0), "a local function's keyword" => (by_local_keyword, 8.0),
    "the second argument" => (by_second, [2.0]), "a kernel in a branch" => (child_in_branch, 112.0),
    "a kernel of one step" => (one_step_in_branch, 112.0),
    "a kernel in a generator" => (child_in_generator, 342.0), "and one deeper" => (child_twice_deep, 684.0),
    "a kernel on an array made there" => (child_on_local, 136.0),
    "a variable of a `let`" => (by_held_name, 7.0), "one that the module does not have" => (by_held_here, 7.0),
    "one that is a tuple" => (by_held_pair, 7.0), "one that a default calls" => (by_held_default, 7.0),
    "one that is a default" => (by_held_as_default, 7.0), "one on an argument taken apart" => (by_held_apart, 7.0),
    "one that its name says writes" => (by_held_bang, 7.0), "one that a type parameter hides" => (by_held_parameter, 7.0),
    "one that is an operator" => (by_held_dots, 7.0), "one that a macro names" => (by_held_macro, 7.0),
    "one named like a reader of the module" => (by_held_same_name, 7.0),
    "one that a macro in a default names" => (by_held_default_macro, 7.0))
@traceable bump_twice(x, v) = (x[1] = x[1] + v; (sum(x), x[1]))
@kernel two_results(x::V) = begin
    a, b = bump_twice(x, 1.0)
    s::Float64 = a + b
end
# A method for views alone, so that the copy has to be one.
@traceable view_only(x::SubArray) = (x[1] = 0.0; sum(x))
@kernel of_view(x::SubArray{Float64,1,V,Tuple{UnitRange{Int}},true}) = begin
    s::Float64 = view_only(x)
end
@kernel of_column(x::SubArray{Float64,1,Matrix{Float64},Tuple{Base.Slice{Base.OneTo{Int}},Int},true}) = begin
    s::Float64 = view_only(x)
end
@kernel cells_of_view(x::SubArray{Float64,1,V,Tuple{UnitRange{Int}},true}, v::V) = begin
    y::V = plate(v, Ref(x)) do vi, xs
        bump(xs, vi)
    end
end
@kernel each_doubled(rows::Vector{V}) = begin
    y = rows .|> doubled!
end
@kernel rank_update(F, v::V) = begin
    s::Float64 = (lowrankupdate!(copy(F), v); 1.0)
end
@kernel record_field(r) = begin
    s::Float64 = of_record(r, 1.0)
end
const View = typeof(view(zeros(3), 1:3))
@kernel record_array(r::@NamedTuple{x::V}) = begin
    s::Float64 = of_record(r, 1.0)
end
@kernel record_view(r::@NamedTuple{x::View}) = begin
    s::Float64 = of_record(r, 1.0)
end
@kernel cell_child(x::V, v::V) = begin
    y::V = plate(v, Ref(x)) do vi, xs
        vi > 0 ? child(xs) + vi : 0.0
    end
end
@kernel sparse_cells(m::SparseMatrixCSC{Float64,Int}, v::V) = begin
    y::V = plate(v, Ref(m)) do vi, mi
        sparse_bump(mi, vi)
    end
end

# A loop with macros, each of which has locals of its own names every time it is
# expanded, that fills an array of its own.
@traceable function fills_own(x)
    y = tanh.(x)
    for i in eachindex(x)
        @inbounds y[i] = y[i] + (@inbounds x[i])
        @simd for j in 1:2
            @fastmath y[i] += 1.0
        end
    end
    y[1] = 0.0
    sum(y)
end

# Work on bound data alone is still done once, at preparation.
const COSTLY = Ref(0)
costly(n) = (COSTLY[] += 1; exp(n))
@kernel beside_own_array(A::Matrix{Float64}, x::V, n::Float64) = begin
    s::Float64 = sum(mul!(zeros(2), A, x)) + costly(n)
end
@kernel beside_copy_in_branch(A::Matrix{Float64}, x::V, n::Float64) = begin
    s::Float64 = x[1] > 0 ? bump(x, costly(n)) + A[1, 1] : 0.0
end
@kernel beside_copy(A::Matrix{Float64}, x::V, n::Float64) = begin
    s::Float64 = bump(x, A[1, 1]) + costly(n)
end

# The endpoint of an object's value is compiled in a generated function.
@kernel noting(shift::V) = begin
    total::Float64 = sum(shift)
    noted(x::V)::Float64 = bump(x, 1.0) + total
    noted_later(x::V)::Float64 = bump_later(x) + total
    noted_picked(x::V)::Float64 = bump_picked(x) + total
    noted_macro(x::V)::Float64 = stored_first(x) + total
end
@traceable bump_later(x) = bump(x, 1.0)
function picked end
@traceable bump_picked(x) = (g = picked(); g(x))
@traceable picked() = bump_later
# A macro that evaluates code cannot be expanded in a generated function.
const FIRST = 1
macro store_first(x, v)
    esc(:($x[$(Core.eval(__module__, :FIRST))] = $v))
end
@traceable stored_first(x) = (@store_first(x, x[1] + 1.0); sum(x))
# The helper, the kernel and its preparation in one call.
function prepared_at_once()
    Core.eval(@__MODULE__, :(@traceable bump_now(x) = bump(x, 1.0)))
    Core.eval(@__MODULE__, :(@kernel bumps_now(x::V) = begin
        s::Float64 = bump_now(x)
    end))
    prepare(Core.eval(@__MODULE__, :bumps_now))
end

# An array within a value that another statement computes.
@traceable bump_first(t) = bump(t.first, 100.0)
@kernel named_field(x::V) = begin
    pair::@NamedTuple{first::V, n::Float64} = (first = x .* 1.0, n = 2.0)
    s::Float64 = bump_first(pair)
    t::Float64 = sum(pair.first)
    return s, t
end
@traceable bump_row(rows) = bump(rows[1], 100.0)
@kernel nested_rows(x::V) = begin
    rows::Vector{V} = [x .* 1.0, x .* 2.0]
    s::Float64 = bump_row(rows)
    t::Float64 = sum(rows[1])
    return s, t
end

# Functions a helper defines that call themselves or each other. The same call is
# read once: read anew each time, `flood` takes a second to prepare, and `way3` 20.
@traceable function fill_from(m)
    visit(i, j) = begin
        if 1 <= i <= 3 && 1 <= j <= 3 && m[i, j] == 0.0
            m[i, j] = 1.0
            visit(i + 1, j); visit(i - 1, j); visit(i, j + 1); visit(i, j - 1)
        end
        nothing
    end
    visit(1, 1); sum(m)
end
@kernel flood(x::Matrix{Float64}) = begin y::Float64 = fill_from(x) end
# Three functions that call each other, in loops and a `try`, with their arguments exchanged.
@traceable function tangled(x, y, n)
    a(p, q, n) = begin
        for i in 1:2; n > 0 && (b(q, p, n - 1); c(p, q, n - 1)); end
        n > 0 ? a(q, p, n - 1) : sum(p)
    end
    b(p, q, n) = begin
        try
            n > 0 && (a(p, q, n - 1); c(q, p, n - 1); b(q, p, n - 1))
        catch
            c(p, q, 0)
        end
        0.0
    end
    c(p, q, n) = begin
        while n > 0; n -= 1; a(q, p, n - 1); b(p, q, n - 1); end
        q[1] += 1.0
        sum(q)
    end
    a(x, y, n)
end
@kernel tangle(x::V, y::V, n::Int) = begin s::Float64 = tangled(x, y, n) end
# Each hands its argument on; the ninth writes.
@traceable function handed_on(x)
    f9(v) = (v[1] += 1.0; sum(v))
    f8(v) = f9(v); f7(v) = f8(v); f6(v) = f7(v); f5(v) = f6(v); f4(v) = f5(v)
    f3(v) = f4(v); f2(v) = f3(v); f1(v) = f2(v)
    f1(x)
end
@kernel hands_on(x::V) = begin s::Float64 = handed_on(x) end
# The name a call leaves behind is written into by the next one.
@traceable function leaves(x)
    y = copy(x)
    step(n) = begin
        n > 0 && step(n - 1)
        y[1] += 1.0
        y = x
        nothing
    end
    step(2); sum(y)
end
@kernel leaves_name(x::V) = begin s::Float64 = leaves(x) end
@traceable function only_reads(x)
    walk(i) = i > length(x) ? 0.0 : x[i] + walk(i + 1) + 0.0 * walk(length(x) + 1)
    walk(1)
end
@kernel only_read(x::V) = begin s::Float64 = only_reads(x) end
@traceable function turned(a, b, c, d)
    f(p, q, r, s, n) = g(p, q, r, s, n)
    g(p, q, r, s, n) = h(p, q, r, s, n)
    h(p, q, r, s, n) = n == 0 ? 0.0 : (p[1] += 1.0; f(q, r, s, p, n - 1))
    f(a, b, c, d, 4)
    a[1] + b[1] + c[1] + d[1]
end
@kernel turn4(a::V, b::V, c::V, d::V) = begin y::Float64 = turned(a, b, c, d) end
@traceable function names_after(x)
    a = copy(x); b = copy(x); c = copy(x); d = copy(x); e = copy(x); f = copy(x); g = copy(x); h = copy(x); i = copy(x); j = copy(x)
    step(n) = n == 0 ? 0.0 : (step(n - 1); a = b; b = c; c = d; d = e; e = f; f = g; g = h; h = i; i = j; j = x; 0.0)
    step(11); a[1] = 5.0; sum(x)
end
@kernel after11(x::V) = begin y::Float64 = names_after(x) end
@traceable function two_ways_in(x, y)
    f1(p, q, n) = f2(p, q, n)
    f2(p, q, n) = f3(p, q, n)
    f3(p, q, n) = f4(p, q, n)
    f4(p, q, n) = f5(p, q, n)
    f5(p, q, n) = f6(p, q, n)
    f6(p, q, n) = f7(p, q, n)
    f7(p, q, n) = f8(p, q, n)
    f8(p, q, n) = f9(p, q, n)
    f9(p, q, n) = (p[1] += 1.0; f10(p, q, n))
    f10(p, q, n) = n == 0 ? 0.0 : f1(q, p, n - 1)
    u5(p, q, n) = f6(p, q, n); u4(p, q, n) = u5(p, q, n); u3(p, q, n) = u4(p, q, n)
    u2(p, q, n) = u3(p, q, n); u1(p, q, n) = u2(p, q, n)
    f1(copy(x), copy(y), 0); u1(x, y, 1)
    x[1] + y[1]
end
@kernel two_ways(x::V, y::V) = begin s::Float64 = two_ways_in(x, y) end
@traceable function ways3(x)
    s = zeros(1)
    f(way, n) = n == 0 ? 0.0 : (s[1] += 1.0; f((way, 1), n - 1) + f((way, 1.0), n - 1) + f((way, true), n - 1))
    f(x, 2); s[1]
end
@kernel way3(x::V) = begin s::Float64 = ways3(x) end

# Functions taken from a tuple that gets shorter: which one runs, only a run can tell.
@traceable sets_nine(a) = (a[1] = 9.0; 1.0)
@traceable plus_one(a) = a[1] + 1.0
@traceable plus_two(a) = a[1] + 2.0
@traceable plus_three(a) = a[1] + 3.0
@traceable plus_four(a) = a[1] + 4.0
@traceable plus_five(a) = a[1] + 5.0
@traceable function steps_within(x)
    go(fs, a) = isempty(fs) ? 0.0 : (first(fs)(a) + go(Base.tail(fs), a))
    go((plus_one, plus_two, plus_three, plus_four, plus_five, sets_nine), x)
end
@kernel shorter_within(x::V) = begin y::Float64 = steps_within(x) end
@traceable next_step(fs, a) = isempty(fs) ? 0.0 : (first(fs)(a) + next_step(Base.tail(fs), a))
@traceable steps_apart(x) = next_step((plus_one, plus_two, plus_three, plus_four, plus_five, sets_nine), x)
@kernel shorter_apart(x::V) = begin y::Float64 = steps_apart(x) end
@traceable function steps_in_loop(x)
    fs, t = (plus_one, plus_two, plus_three, plus_four, plus_five, sets_nine), 0.0
    while !isempty(fs)
        t += first(fs)(x)
        fs = Base.tail(fs)
    end
    t
end
@kernel shorter_in_loop(x::V) = begin y::Float64 = steps_in_loop(x) end
@traceable from_record(x) = (o = (; first = plus_one, second = sets_nine); o.second(x))
@kernel out_of_record(x::V) = begin y::Float64 = from_record(x) end
@traceable function from_list(x)
    t = 0.0
    for f in [plus_one, sets_nine]
        t += f(x)
    end
    t
end
@kernel out_of_list(x::V) = begin y::Float64 = from_list(x) end
# A name that means one thing where a local function is defined, and another where
# it is called.
@traceable function parameter_named_alike(x)
    p = x
    g(c) = (p[1] = c; 0.0)
    h(p) = g(5.0) + sum(p)
    h(copy(x)) + sum(x)
end
@kernel alike_parameter(x::V) = begin y::Float64 = parameter_named_alike(x) end
@traceable function row_named_alike(x)
    row = x
    put(c) = (row[1] += c; 0.0)
    for row in [copy(x), copy(x)]
        put(1.0)
    end
    sum(x)
end
@kernel alike_row(x::V) = begin y::Float64 = row_named_alike(x) end
@traceable function lambda_named_alike(x)
    v = x
    put() = (v[1] += 1.0; 0.0)
    sum(map(v -> v + put(), copy(x))) + sum(x)
end
@kernel alike_lambda(x::V) = begin y::Float64 = lambda_named_alike(x) end
@traceable function let_named_alike(x)
    p = copy(x)
    turn() = (p = x; 0.0)
    let p = 1.0
        turn()
    end
    p[1] = 7.0
    sum(x)
end
@kernel alike_let(x::V) = begin y::Float64 = let_named_alike(x) end
# What a name is at an early `return` counts as well as at the end.
@traceable function set_before_return(x)
    y = copy(x)
    function g(c)
        if c > 0
            y = x
            return 0.0
        end
        y = copy(x)
        1.0
    end
    g(1)
    y[1] = 5.0
    sum(x)
end
@kernel early_return(x::V) = begin y::Float64 = set_before_return(x) end
# An argument that puts the input into the one before it.
@traceable function filled_by_argument(x)
    f(v, w) = (v[1][1] = 5.0; 0.0)
    v = Any[[0.0]]
    f(v, (v[1] = x; 1)) + sum(x)
end
@kernel later_argument(x::V) = begin y::Float64 = filled_by_argument(x) end
# A container is filled while a loop, comprehension or parameter gives its name
# another meaning. Afterwards the name is the container again.
@traceable function filled_in_loop(x)
    row = Any[[0.0]]
    q = row
    for row in 1:2
        for row in 1:2
            q[1] = x
        end
    end
    row[1][1] = 5.0
    sum(x)
end
@kernel loop_hides(x::V) = begin y::Float64 = filled_in_loop(x) end
@traceable function filled_in_list(x)
    p = Any[[0.0]]
    q = p
    t = sum([(q[1] = x; p) for p in 1:2])
    p[1][1] = 5.0
    t + sum(x)
end
@kernel list_hides(x::V) = begin y::Float64 = filled_in_list(x) end
@traceable function filled_in_call(x)
    p = Any[[0.0]]
    q = p
    h(p) = (q[1] = x; error("stop"))
    try
        h(1.0)
    catch
        p[1][1] = 5.0
    end
    sum(x)
end
@kernel call_hides(x::V) = begin y::Float64 = filled_in_call(x) end
# A function that outlives the place that made it.
@traceable function out_of_let(x)
    p = copy(x)
    f = let p = x
        () -> (p[1] = 5.0; 0.0)
    end
    f() + sum(x) + sum(p)
end
@kernel let_makes(x::V) = begin y::Float64 = out_of_let(x) end
@traceable function out_of_call(x)
    make(p) = c -> (p[1] = c; 0.0)
    g, h = make(copy(x)), make(x)
    g(1.0) + h(2.0) + sum(x)
end
@kernel call_makes(x::V) = begin y::Float64 = out_of_call(x) end
@traceable function out_of_loop(x)
    f = () -> 0.0
    for r in (copy(x), x)
        f = () -> (r[1] = 5.0; 0.0)
    end
    f() + sum(x)
end
@kernel loop_makes(x::V) = begin y::Float64 = out_of_loop(x) end
@traceable writer_of(p) = c -> (p[1] = c; 0.0)
@traceable out_of_apart(x) = (g = writer_of(x); g(5.0) + sum(x))
@kernel apart_makes(x::V) = begin y::Float64 = out_of_apart(x) end
# A function that writes, handed on through a value, by another function, or from a
# constant list. What it is called on is written into.
@traceable runs_second(o, a) = o.second(a)
@traceable function runs_all(fs, a)
    t = 0.0
    for f in fs
        t += f(a)
    end
    t
end
@traceable runs(f, a) = f(a)
@traceable picks(n) = [plus_one, plus_two, sets_nine][n]
const LISTED = Function[plus_one, sets_nine]
const NAMED = Dict{Symbol,Function}(:one => plus_one, :nine => sets_nine)
@traceable in_record(x) = (o = (; first = plus_one, second = sets_nine); runs_second(o, x))
@traceable in_list(x) = runs_all([plus_one, sets_nine], x)
@traceable by_field(x) = (o = (; first = plus_one, second = sets_nine); runs(o.second, x))
@traceable by_result(x) = picks(3)(x)
@traceable from_constant(x) = LISTED[2](x) + NAMED[:nine](x)
@kernel hands_record(x::V) = begin y::Float64 = in_record(x) end
@kernel hands_list(x::V) = begin y::Float64 = in_list(x) end
@kernel hands_field(x::V) = begin y::Float64 = by_field(x) end
@kernel hands_result(x::V) = begin y::Float64 = by_result(x) end
@kernel hands_constant(x::V) = begin y::Float64 = from_constant(x) end
# By another statement.
@kernel hands_statement(x::V) = begin
    fs::Tuple{Function,Function} = (plus_one, sets_nine)
    y::Float64 = fs[2](x)
end
@kernel hands_picked(x::V) = begin
    f::Function = picks(3)
    y::Float64 = f(x)
end
# What `local`, `let`, a default value or `outer` does to a name.
@traceable function name_is_local(x)
    y = copy(x)
    g() = (y = x; 0.0)
    function f()
        local y = 1.0
        g()
        y = 2.0
        0.0
    end
    f()
    y[1] = 5.0
    sum(x)
end
@kernel local_hides(x::V) = begin y::Float64 = name_is_local(x) end
@traceable function leaves_hidden(x)
    p = Any[[0.0]]
    q = p
    function f()
        for p in (1, 2)
            q[1] = x
            return 0.0
        end
        p = Any[[0.0]]
        0.0
    end
    f()
    p[1][1] = 5.0
    sum(x)
end
@kernel return_hides(x::V) = begin y::Float64 = leaves_hidden(x) end
@traceable function lets_two(x)
    p = x
    let (p, q) = (copy(x), 1)
        p[1] = 2.0
    end
    let p::Vector{Float64} = copy(x)
        p[1] = 3.0
    end
    p[1] = 5.0
    sum(x)
end
@kernel let_targets(x::V) = begin y::Float64 = lets_two(x) end
@traceable function outer_named(x)
    y = copy(x)
    for outer y in (x,)
    end
    y[1] = 5.0
    sum(x)
end
@kernel outer_loop(x::V) = begin y::Float64 = outer_named(x) end
@traceable function default_named(x)
    y = copy(x)
    h(n, b = y) = (y = x; 0.0)
    h(1)
    y[1] = 5.0
    sum(x)
end
@kernel default_value(x::V) = begin y::Float64 = default_named(x) end
# An entry of a tuple that puts the input into the one before it.
@traceable function filled_by_entry(x)
    v = Any[[0.0]]
    t = (v, (v[1] = x; 1))
    t[1][1][1] = 5.0
    sum(x)
end
@kernel later_entry(x::V) = begin y::Float64 = filled_by_entry(x) end
# A function that writes only into an array of its own, beside one that reads: no copy.
@traceable own_first_entry(a) = (b = copy(a); b[1] = 1.0; b)
@traceable solves(f, g, a) = (r = f(a); g(a) + r[1])
@traceable calls_after_sort(f, a) = (rows = [copy(a), copy(a)]; foreach(sort!, rows); f(a) + rows[1][1])
@traceable solves_here(x) = solves(own_first_entry, a -> sum(a), x)
@traceable sorts_here(x) = calls_after_sort(a -> sum(a), x)
@kernel solver_reads(x::V) = begin y::Float64 = solves_here(x) end
@kernel sorter_reads(x::V) = begin y::Float64 = sorts_here(x) end
# A closure or a callable object under a name ending in `!`: the name says it writes.
const shrink! = let by = 0.5
    a -> (a .*= by; sum(a))
end
const pulls = let by = 0.5
    (du, u) -> (du .= -by .* u; nothing)
end
struct AtLeast
    low::Float64
end
(c::AtLeast)(a) = (a .= max.(a, c.low); a)
@traceable drifts(f!, u) = (f!(u, u); sum(u))
@traceable clamps(f!, u) = (f!(u); sum(u))
@traceable by_each_row(f!, u) = (rows = [u]; f!.(rows); foreach(f!, rows); foreach(r -> f!(r), rows); sum(u))
@traceable drifts_here(x) = drifts(pulls, x)
@traceable clamps_here(x) = clamps(AtLeast(5.0), x)
@traceable shrinks_here(x) = by_each_row(shrink!, x) + shrink!(x)
# It holds nothing, so that its type is like that of a function with a name.
const halve! = a -> (a .*= 0.5; sum(a))
@traceable halves_here(x) = by_each_row(halve!, x) + halve!(x)
@kernel named_plain(x::V) = begin y::Float64 = halves_here(x) end
@kernel named_closure(x::V) = begin y::Float64 = drifts_here(x) end
@kernel named_object(x::V) = begin y::Float64 = clamps_here(x) end
@kernel named_constant(x::V) = begin y::Float64 = shrinks_here(x) end
# A helper that gives back a function that writes, as it is or within a record.
@traceable makes_writer(c) = z -> (z[1] = c; 0.0)
@traceable makes_pair(c) = (; get = plus_one, put = z -> (z[1] = c; 0.0))
@traceable made_and_called(x) = (v = makes_writer(1.5); v(x) + makes_writer(2.5)(x) + sum(x))
@traceable made_in_record(x) = (o = makes_pair(1.5); o.put(x) + sum(x))
@traceable made_and_passed(x) = runs(makes_writer(1.5), x) + sum(x)
@kernel gives_writer(x::V) = begin y::Float64 = made_and_called(x) end
@kernel gives_record(x::V) = begin y::Float64 = made_in_record(x) end
@kernel passes_writer(x::V) = begin y::Float64 = made_and_passed(x) end
# Constants that hold one further down.
struct HoldsOne
    f::Function
end
const OPTIONS = (; table = Function[plus_one, sets_nine])
const HOLDS_ONE = HoldsOne(sets_nine)
const ONE_KIND = [sets_nine]
@traceable from_within(x) = OPTIONS.table[2](x) + HOLDS_ONE.f(x) + ONE_KIND[1](x)
@kernel within_constant(x::V) = begin y::Float64 = from_within(x) end
# Chosen by a branch, and statements that are one call.
@traceable by_branch(x) = (f = length(x) > 1 ? LISTED[2] : plus_one; foreach(f, [x]); sum(x))
@kernel chosen_function(x::V) = begin y::Float64 = by_branch(x) end
@traceable gives_list() = [plus_one, sets_nine]
@kernel one_call(x::V) = begin
    fs = gives_list()
    f = fs[2]
    y::Float64 = runs(f, x)
end
@kernel one_map(x::V) = begin
    fs = gives_list()
    f = fs[2]
    ys::V = map(f, [x])
    y::Float64 = sum(ys)
end
@kernel closure_statement(x::V) = begin
    put = a -> (a[1] = 9.0; 1.0)
    y::Float64 = put(x)
end
@kernel list_in_cells(x::V) = begin
    fs = gives_list()
    ys::V = plate([1.0, 2.0], Ref(x), Ref(fs)) do v, a, gs
        gs[2](a) * v
    end
    y::Float64 = ys[1]
end
# Options with one function that writes only into its own copy: no copy.
@traceable solves_by(o, x) = (r = o.residual(x); r[1] * o.scale + sum(x))
@traceable with_options(x) = (scale = 2.0; solves_by((; residual = own_first_entry, scale), x))
@kernel options_read(x::V) = begin y::Float64 = with_options(x) end
# Many local functions that only read, each calling two others: read in full, no copy.
@eval @traceable function crowd_reads(x)
    $((:($(Symbol(:g, i))(n) = (b = zeros(2); b[1] = x[1];
        n <= 0 ? b[1] : $(Symbol(:g, i % 16 + 1))(n - 1) + $(Symbol(:g, (i + 4) % 16 + 1))(n - 2))) for i in 1:16)...)
    g1(5) + sum(x)
end
@kernel crowd_read(x::V) = begin y::Float64 = crowd_reads(x) end
# The name also counts where the function is passed on under another one.
const at_least! = AtLeast(5.0)
@traceable passes_names(x) = (rows = [x]; foreach(at_least!, rows); runs(shrink!, x) + runs(a -> sum(at_least!(a)), x))
@kernel names_passed(x::V) = begin y::Float64 = passes_names(x) end
# A statement that is one call and writes into a later argument.
const shrink_by! = let least = 0.1
    (by, a) -> (a .*= max(by, least); sum(a))
end
(c::AtLeast)(more, a) = (a .= max.(a, c.low + more); a)
@kernel named_statement(by::Float64, x::V) = begin y::Float64 = shrink_by!(by, x) end
@kernel object_statement(more::Float64, x::V) = begin y::V = at_least!(more, x) end
@kernel renamed_statement(x::V) = begin
    f = shrink!
    y::Float64 = f(x)
end
# Statements that only name a constant, and one of another module.
module Settings
    using ReactiveKernels
    @traceable sets_first(a) = (a[1] = 9.0; 1.0)
    const STEPS = Function[sum, sets_first]
end
@kernel constant_statement(x::V) = begin
    f = sets_nine
    held = HOLDS_ONE
    y::Float64 = f(x) + held.f(x) + Settings.STEPS[2](x)
end
# A function that a branch or an index of another statement chooses.
@kernel branch_statement(x::V) = begin
    f = x[1] > 0 ? sets_nine : plus_one
    y::Float64 = f(x)
end
@kernel maybe_statement(x::V) = begin
    f = x[1] > 0 ? sets_nine : nothing
    y::Float64 = f === nothing ? 0.0 : f(x)
end
@kernel index_statement(x::V, i::Int) = begin
    f = (plus_one, sets_nine)[i]
    y::Float64 = f(x)
end
# A closure or an object whose name stands behind a dot.
module Named
    const pull! = let by = 0.5
        a -> (a .*= by; sum(a))
    end
end
const PULLS = (; pull! = Named.pull!)
@traceable by_dotted_name(x) = runs(Named.pull!, x) + runs(PULLS.pull!, x)
@kernel dotted_name(x::V) = begin y::Float64 = by_dotted_name(x) end
@kernel dotted_statement(x::V) = begin y::Float64 = runs(Named.pull!, x) end
@traceable normalizes(x) = (foreach(LinearAlgebra.normalize!, [x]); sum(x))
@kernel dotted_julia(x::V) = begin y::Float64 = normalizes(x) end
# The last statement of a helper names the function that it gives back.
@traceable function makes_long(c)
    function step(a)
        a[1] = c
        1.0
    end
end
@traceable makes_short(c) = begin
    step(a) = (a[1] = c; 1.0)
end
@traceable makes_named(c) = begin
    step = a -> (a[1] = c; 1.0)
end
@kernel long_maker(x::V) = begin
    f = makes_long(9.0)
    y::Float64 = f(x)
end
@kernel short_maker(x::V) = begin
    f = makes_short(9.0)
    y::Float64 = f(x)
end
@kernel named_maker(x::V) = begin
    f = makes_named(9.0)
    y::Float64 = f(x)
end
@traceable calls_makers(x) = runs(makes_long(9.0), x) + makes_short(9.0)(x) + makes_named(9.0)(x)
@kernel makers_called(x::V) = begin y::Float64 = calls_makers(x) end
# A kernel is read for writes when it is prepared. Before Julia 1.12 the first look
# at a name that a module has only from a `using` binds it for good.
module Exporting
    export lower, upper, entry, total
    lower, upper, entry, total = 1.0, 2.0, 3.0, 4.0
end
# The same in a list or a record that a helper gives back.
@traceable function makes_each(c)
    map(1:2) do k
        function step(a)
            a[1] = c * k
            1.0
        end
    end
end
@traceable function makes_listed(c)
    one(k) = begin
        function step(a)
            a[1] = c * k
            1.0
        end
    end
    [one(k) for k in 1:2]
end
@traceable function makes_paired(c)
    one(k) = (step(a) = (a[1] = c * k; 1.0))
    (sum, one(1))
end
@traceable makes_record(c) = (; first = sum, second = let k = c
    step(a) = (a[1] = k; 1.0)
end)
@kernel each_maker(x::V) = begin
    f = makes_each(9.0)
    y::Float64 = f[2](x)
end
@kernel listed_maker(x::V) = begin
    f = makes_listed(9.0)
    y::Float64 = f[2](x)
end
@kernel pair_maker(x::V) = begin
    f = makes_paired(9.0)
    y::Float64 = f[2](x)
end
@kernel record_maker(x::V) = begin
    f = makes_record(9.0)
    y::Float64 = f.second(x)
end
# One that takes the array by keyword.
@traceable by_its_keyword(x) = (o = HoldsOne((c; a = [1.0]) -> (a[1] = c; 1.0)); o.f(9.0; a = x))
@kernel its_keyword(x::V) = begin y::Float64 = by_its_keyword(x) end
@traceable function needs_keyword(x)
    weigh(c; rows) = c * rows[1]
    o = HoldsOne(weigh)
    o.f(2.0; rows = x)
end
@kernel its_needed_keyword(x::V) = begin y::Float64 = needs_keyword(x) end
struct Weighs{F}
    f::F
    by::Float64
end
@traceable function weighs_keyword(x)
    weigh(c; rows) = c * rows[1]
    o = Weighs(weigh, 1.0)
    o.f(2.0; rows = x)
end
@kernel its_typed_keyword(x::V) = begin y::Float64 = weighs_keyword(x) end
# A closure written in place that a call gives back.
@traceable holds_it(f) = HoldsOne(f)
@traceable given_back(x) = (m = HoldsOne(a -> (a[1] = 9.0; 1.0)); m.f(x) + Dict(:f => a -> (a[2] = 9.0; 1.0))[:f](x))
@kernel gives_back(x::V) = begin y::Float64 = given_back(x) end
@kernel back_statement(x::V) = begin
    m = holds_it(a -> (a[1] = 9.0; 1.0))
    y::Float64 = m.f(x)
end
# One array held twice is one array in the copy.
@traceable writes_first(rows) = (rows[1][1] = 9.0; rows[2][1])
@kernel shared_rows(x::V) = begin
    rows = [x, x]
    filled = fill(x, 2)
    pair = (x, x)
    y::Float64 = writes_first(rows) + writes_first(filled) + writes_first(pair)
end
@traceable first_is(s) = (s[1] = 1.0; s[2] === s ? 2.0 : 3.0)
@kernel holds_itself(s::Vector{Any}) = begin y::Float64 = first_is(s) end
# Statements that make a closure which only reads, beside a write into their own array.
@traceable weighs_by(s) = (b = zeros(3); b[1] = s; a -> sum(a) * b[1])
@traceable by_own_copy(x) = (o = Weighs(a -> (r = copy(a); r[1] = 0.0; sum(r)), 2.0); o.f(x) * o.by)
@kernel read_by_record(x::V) = begin y::Float64 = by_own_copy(x) end
@kernel read_by_closure(x::V) = begin
    f = a -> (r = copy(a); r[1] = 0.0; sum(r))
    y::Float64 = f(x)
end
@kernel reads_by_closure(x::V) = begin
    f = weighs_by(2.0)
    o = (; c = sort!(copy(x)), g = a -> sum(a))
    y::Float64 = f(x) + o.g(x) + o.c[1]
end
own_first_entry_sum(a) = (r = copy(a); r[1] = 0.0; sum(r))
reads_by_hand(x) = (f = weighs_by(2.0); f(x) + sum(x) + sort!(copy(x))[1])
# The same shapes without a write.
@traceable function reads_alike(x)
    total(p) = sum(p)
    row = 0.0
    for row in 1:2
        row += total(x)
    end
    row + sum(map(f -> f(x), (plus_one, plus_two)))
end
@kernel only_alike(x::V) = begin y::Float64 = reads_alike(x) end

# A child kernel that writes into its input, called as Julia calls a function: with a
# keyword, an omitted default, a splat or a `do` block, and off the straight line.
@kernel child_by(x::V; by::Float64 = 100.0) = begin
    s::Float64 = bump(x, by)
end
@kernel child_last(x::V, by::Float64 = 100.0) = begin
    s::Float64 = bump(x, by)
end
@kernel child_applies(f, x::V; by::Float64 = 100.0) = begin
    s::Float64 = f(x, by)
end
@kernel called_keyword(x::V) = begin
    s::Float64 = child_by(x; by = 100.0)
    t::Float64 = sum(x)
    return s, t
end
@kernel called_omitted(x::V) = begin
    s::Float64 = child_by(x)
    t::Float64 = sum(x)
    return s, t
end
@kernel called_optional(x::V) = begin
    s::Float64 = child_last(x)
    t::Float64 = sum(x)
    return s, t
end
@kernel called_arm(x::V) = begin
    s::Float64 = x[1] > 0.0 ? child_by(x; by = 100.0) : 0.0
    t::Float64 = sum(x)
    return s, t
end
@kernel called_turns(x::V) = begin
    s::Float64 = sum([child_by(x; by = w) for w in (100.0,)])
    t::Float64 = sum(x)
    return s, t
end
@kernel called_splat(x::V) = begin
    both::Tuple{V,Float64} = (x, 100.0)
    s::Float64 = child_last(both...)
    t::Float64 = sum(x)
    return s, t
end
@kernel called_do(x::V) = begin
    s::Float64 = child_applies(x) do z, by
        bump(z, by)
    end
    t::Float64 = sum(x)
    return s, t
end
@kernel called_dotted(x::V) = begin
    rows::Vector{V} = [x .* 1.0]
    s::Float64 = sum(child_by.(rows; by = 100.0))
    t::Float64 = sum(rows[1])
    return s, t
end
@kernel called_cells(x::V, v::V) = begin
    s::Float64 = sum(plate(v) do vi; child_by(x; by = vi); end)
    t::Float64 = sum(x)
    return s, t
end
const CHILD_CALLS = (; called_keyword, called_omitted, called_optional, called_arm, called_turns,
                     called_splat, called_do, called_dotted)

# A default that writes into an earlier argument: filled by the call, by a recipe of
# the kernel that calls it, or in an arm.
@kernel default_writes(x::V, s::Float64 = bump(x, 100.0), u::Float64 = sum(x)) = begin
    t::Float64 = s + sum(x)
    return s, t, u
end
@kernel keyword_default_writes(x::V; s::Float64 = bump(x, 100.0), u::Float64 = sum(x)) = begin
    t::Float64 = s + sum(x)
    return s, t, u
end
@kernel child_default_writes(x::V) = begin
    (s::Float64, t::Float64, u::Float64) = default_writes(x)
    t2::Float64 = t + sum(x) - 6.0
    return s, t2, u
end
@kernel child_default_arm(x::V) = begin
    s::Float64 = x[1] > 0.0 ? sum(default_writes(x)) : 0.0
    t::Float64 = sum(x)
    return s, t
end
@kernel default_reads(x::V, s::Float64 = sum(x)) = begin
    t::Float64 = s + sum(x)
    return s, t
end
default_with(v) = @kernel function default_captures(x::V, s::Float64 = bump(x, v))
    t::Float64 = sum(x)
    return s, t
end

# An array made by its type is new, and what it is made with is only read: a size,
# here of no known type, and an array of numbers.
const MADE_BY_TYPE = (:(Vector{Float64}(undef, n)), :(Vector{eltype(x)}(undef, n)),
    :(Base.Array{Float64,1}(undef, n)), :(Array{Float64}(undef, (n,)...)), :(Vector(undef, n)),
    :(BitVector(undef, n)), :(first(Vector{Float64}.(undef, (n, n)))), :(Vector{Float64}(x)))
const READ_BY_TYPE = map(enumerate(MADE_BY_TYPE)) do (k, made)
    helper = Symbol(:made_by_type_, k)
    @eval @traceable function $helper(x, n)
        y = $made
        for i in eachindex(x)
            y[i] = 2.0 * x[i]
        end
        y[1:1] .= 0.0
        sum(y)
    end
    string(made) => @eval @kernel $(Symbol(:reads_by_type_, k))(x::V, n) = s::Float64 = $helper(x, n)
end
# But not where the new array holds an array it was given, or is a view of it.
struct Sharing{T} <: AbstractVector{T}
    entries::Vector{T}
end
Base.size(s::Sharing) = size(s.entries)
Base.getindex(s::Sharing, i::Int) = s.entries[i]
Base.setindex!(s::Sharing, v, i::Int) = (s.entries[i] = v)
@traceable clears_entry(rows, n) = (y = Vector{Vector{Float64}}(rows); y[1][1] = 0.0; sum(y[1]) + n)
@traceable clears_stored(x, n) = (y = Vector{Vector{Float64}}(undef, n); y[1] = x; y[1][1] = 0.0; sum(x))
@traceable clears_shared(x, n) = (y = Sharing{Float64}(x); y[1] = 0.0; sum(x) + n)
@traceable clears_renamed(x, n) = (Vector = Sharing; y = Vector{Float64}(x); y[1] = 0.0; sum(x) + n)
@kernel by_entry(rows::Vector{V}, n) = s::Float64 = clears_entry(rows, n)
@kernel by_stored(x::V, n) = s::Float64 = clears_stored(x, n)
@kernel by_shared(x::V, n) = s::Float64 = clears_shared(x, n)
@kernel by_renamed(x::V, n) = s::Float64 = clears_renamed(x, n)
# A constructor of the author's may keep the array that it is given: one for a type of the
# author's, and one for a type of Julia's that takes an argument of a type of the author's.
Sharing{T}(::UndefInitializer, entries::Vector{T}) where {T} = Sharing{T}(entries)
Sharing(::UndefInitializer, entries::Vector{T}) where {T} = Sharing{T}(entries)
struct Keep end
struct Other end
# Of which type its value is, only the function itself says.
pick(f) = isbitstype(typeof(f)) ? Keep() : Other()
@traceable bits_of(x, k) = BitVector(undef, x, k)
# This one makes no array: `Array` and these two types have only the empty type in common, by
# which Julia 1.10 finds it for `Vector{Float64}(x)` as well.
abstract type Unrelated end
(::Type{T})(x::AbstractVector) where {T<:Union{Unrelated,Keep}} = x
Base.BitVector(::UndefInitializer, x::BitVector, ::Keep) = x
Base.BitVector(::UndefInitializer, ::Keep, ::Keep; x) = x
Base.Vector{Float64}(x::Vector{Float64}, ::Keep) = x
Base.Vector(s::Sharing{Float64}) = s.entries
Base.Vector{Float64}(s::Sharing{Float64}) = s.entries
const KEPT_BY_ANOTHER = map(enumerate((
    (:(Sharing{Float64}(undef, x)), :V), (:(Sharing{eltype(x)}(undef, x)), :V), (:(Sharing(undef, x)), :V), (:(Sharing{Float64}(undef, x)), :Any),
    (:(BitVector(undef, x, Keep())), :BitVector), (:(BitVector(undef, x, Keep())), :Any), (:(BitVector(undef, (x, Keep())...)), :BitVector),
    (:(BitVector(undef, Keep(), Keep(); x)), :BitVector), (:(Vector{Float64}(x, Keep())), :V), (:(Vector{eltype(x)}(x, Keep())), :V),
    (:(Vector{Float64}(x, Keep())), :Any), (:(Vector(x)), :(Sharing{Float64})), (:(Vector{Float64}(x)), :(Sharing{Float64})),
    (:(Vector(x)), :AbstractVector), (:(Vector{Float64}(x)), :(AbstractVector{Float64})),
    (:(begin k = x[1] ? Keep() : identity; BitVector(undef, x, k) end), :BitVector),
    (:(BitVector(undef, x, pick(t -> t))), :BitVector), (:(begin k = pick(t -> t); BitVector(undef, x, k) end), :BitVector),
    # The same function is read first with a `k` whose type is known.
    (:(begin k = Other(); length(x) > 9 && bits_of(x, k); k = pick(t -> t); bits_of(x, k) end), :BitVector),
    (:(begin k = Other(); g() = BitVector(undef, x, k); length(x) > 9 && g(); k = pick(t -> t); g() end), :BitVector),
    (:(Vector{Float64}(x)), :Any), (:(V(x)), :Any), (:(Vector{eltype(x)}(x)), :Any), (:(Vector{Float64}((x,)...)), :Any),
    # Known to be wrong: `x` has no known type and `Vector` no parameters.
    (:(Vector(x)), :Any)))) do (k, (made, T))
    helper = Symbol(:kept_by_another_, k)
    @eval @traceable $helper(x) = (y = $made; y[1] = 0; 1.0 * sum(x))
    x = [3.0, 1.0]
    (replace(string(Base.remove_linenums!(made), ", x::", T), r"\s+" => " "), T === :BitVector || Meta.isexpr(made, :call) && made.args[1] === :BitVector ? BitVector([1, 0, 1]) :
         occursin("Keep", string(made)) || occursin("undef", string(made)) ? x : Sharing{Float64}(x),
     @eval @kernel $(Symbol(:keeps_by_another_, k))(x::$T) = s::Float64 = $helper(x))
end

@testset "inputs stay as they are" begin

@testset "repeat with and without a count: $name" for (name, form) in FORMS
    x = [1.0, 2.0, 4.0]
    @test keeps(form(repeated_input), 6.0, x)
    @test keeps(form(repeated_matrix), 6.0, [1.0 2.0 4.0])
    @test keeps(form(repeated_outer), 12.0, x, nothing)
    @test keeps(form(repeated_outer), 13.0, x, 1)
    @test keeps(form(repeated_options), 12.0, x, (; outer = nothing))
    @test keeps(form(repeated_options), 20.0, x, (;))
    @test keeps(form(repeated_splat), 12.0, x, ())
    @test keeps(form(repeated_splat), 13.0, x, (1,))
    @test keeps(form(repeated_step), 8.0, x)
    @test keeps(form(repeated_keyword), 8.0, x)
    @test keeps(form(repeated_args), 8.0, x, ())
    @test keeps(form(repeated_cell), [6.0, 9.0], x, [0.0, 3.0])
    @test keeps(form(repeated_cell; bound = (; x)), [6.0, 9.0], [0.0, 3.0])
    @test x == [1.0, 2.0, 4.0]
end

@testset "however the call is written: $name" for (name, form) in FORMS
    x = [3.0, 1.0, 2.0]
    @testset "$how" for (how, (k, expected)) in REACHED
        @test keeps(form(k), expected, x)
    end
    @test keeps(form(each_doubled), [[6.0, 2.0], [8.0]], [[3.0, 1.0], [4.0]])
    rows = [[3.0, 1.0], [4.0, 2.0]]
    for idx in (1:2, [1, 2], [true, true])
        @test keeps(form(by_rows), 3.0, rows, idx)
    end
    @test keeps(form(by_dotted_entry), 104.0, rows, 1)
    @test keeps(form(by_untyped_first), 27.0, x, [9.0])
    F, v = cholesky(Symmetric([4.0 1.0; 1.0 5.0])), [1.0, 2.0]
    @test form(rank_update)(F, v) == 1.0 && v == [1.0, 2.0]
    @test keeps(form(sparse_cells), [4.0, 13.0], sparse([1.0 0.0; 0.0 2.0]), [1.0, 10.0])
    @test keeps(form(cell_child), [113.0, 122.0], x, [1.0, 10.0])
    @test keeps(form(two_results), 11.0, x)
    @test keeps(form(by_input), 7.0, x, bump)
    @test keeps(form(of_view), 3.0, view([9.0; x; 9.0], 2:4))
    @test keeps(form(of_column), 3.0, view([x x], :, 2))
    @test keeps(form(cells_of_view), [7.0, 16.0], view([9.0; x; 9.0], 2:4), [1.0, 10.0])
    # A field keeps its type, and the kept copy its storage.
    for r in ((; x = view(x, 1:3)), (; x = view([0.0; x], 2:4), n = 1), (; x = copy(x)))
        @test keeps(form(record_field), 7.0, r)
    end
end
@testset "a recursion whose argument grows is read to its end" begin
    @test keeps(prepare(by_recursion), 3.0, [1.0, 2.0, 3.0])
end
@testset "local functions that call each other: $name" for (name, form) in FORMS
    x, y = [1.0, 2.0], [3.0, 4.0]
    @test keeps(form(flood), fill_from(zeros(3, 3)), zeros(3, 3))
    @test keeps(form(tangle), tangled(copy(x), copy(y), 3), x, y, 3)
    @test keeps(form(hands_on), 4.0, x)
    @test keeps(form(leaves_name), leaves(copy(x)), x)
    # What each passes on differs from call to call.
    @test keeps(form(turn4), turned(copy(x), copy(y), 2x, 2y), x, y, 2x, 2y)
    @test keeps(form(after11), names_after(copy(x)), x)
    @test keeps(form(two_ways), two_ways_in(copy(x), copy(y)), x, y)
    @test keeps(form(way3), 4.0, x)
    @test keeps(form(only_read), 3.0, x)
    # Reading alone makes no copy: Julia keeps `walk` in a box, and that is all.
    @test warm_bytes(form(only_read), x) == warm_bytes(only_reads, x)
end
@testset "a function that only a run can tell: $name" for (name, form) in FORMS
    x = [1.0, 2.0]
    @test keeps(form(shorter_within), steps_within(copy(x)), x)
    @test keeps(form(shorter_apart), steps_apart(copy(x)), x)
    @test keeps(form(shorter_in_loop), steps_in_loop(copy(x)), x)
    @test keeps(form(out_of_record), from_record(copy(x)), x)
    @test keeps(form(out_of_list), from_list(copy(x)), x)
end
@testset "one name with two meanings: $name" for (name, form) in FORMS
    x = [1.0, 2.0]
    @test keeps(form(alike_parameter), parameter_named_alike(copy(x)), x)
    @test keeps(form(alike_row), row_named_alike(copy(x)), x)
    @test keeps(form(alike_lambda), lambda_named_alike(copy(x)), x)
    @test keeps(form(alike_let), let_named_alike(copy(x)), x)
    @test keeps(form(early_return), set_before_return(copy(x)), x)
    @test keeps(form(later_argument), filled_by_argument(copy(x)), x)
    @test keeps(form(loop_hides), filled_in_loop(copy(x)), x)
    @test keeps(form(list_hides), filled_in_list(copy(x)), x)
    @test keeps(form(call_hides), filled_in_call(copy(x)), x)
    @test keeps(form(local_hides), name_is_local(copy(x)), x)
    @test keeps(form(return_hides), leaves_hidden(copy(x)), x)
    @test keeps(form(let_targets), lets_two(copy(x)), x)
    @test keeps(form(outer_loop), outer_named(copy(x)), x)
    @test keeps(form(default_value), default_named(copy(x)), x)
    @test keeps(form(later_entry), filled_by_entry(copy(x)), x)
    @test keeps(form(only_alike), reads_alike(x), x)
    @test warm_bytes(form(only_alike), x) == warm_bytes(reads_alike, x)
end
@testset "a function handed on: $name" for (name, form) in FORMS
    x = [2.0, 1.0]
    @test keeps(form(hands_record), in_record(copy(x)), x)
    @test keeps(form(hands_list), in_list(copy(x)), x)
    @test keeps(form(hands_field), by_field(copy(x)), x)
    @test keeps(form(hands_result), by_result(copy(x)), x)
    @test keeps(form(hands_constant), from_constant(copy(x)), x)
    @test keeps(form(hands_statement), 1.0, x)
    @test keeps(form(hands_picked), 1.0, x)
    @test keeps(form(solver_reads), 4.0, x)
    @test keeps(form(sorter_reads), 4.0, x)
    @test warm_bytes(form(solver_reads), x) <= warm_bytes(solves_here, x)
    @test warm_bytes(form(sorter_reads), x) <= warm_bytes(sorts_here, x)
end
@testset "a function told by its name or its maker: $name" for (name, form) in FORMS
    x = [2.0, 1.0]
    @test keeps(form(named_closure), drifts_here(copy(x)), x)
    @test keeps(form(named_object), clamps_here(copy(x)), x)
    @test keeps(form(named_constant), shrinks_here(copy(x)), x)
    @test keeps(form(named_plain), halves_here(copy(x)), x)
    @test keeps(form(gives_writer), made_and_called(copy(x)), x)
    @test keeps(form(gives_record), made_in_record(copy(x)), x)
    @test keeps(form(passes_writer), made_and_passed(copy(x)), x)
    @test keeps(form(within_constant), from_within(copy(x)), x)
    @test keeps(form(chosen_function), by_branch(copy(x)), x)
    for k in (one_call, one_map, closure_statement, list_in_cells)
        @test keeps(form(k), 1.0, x)
    end
    @test keeps(form(names_passed), passes_names(copy(x)), x)
    @test keeps(form(gives_back), given_back(copy(x)), x)
    @test keeps(form(renamed_statement), shrink!(copy(x)), x)
    @test keeps(form(named_statement), 1.5, 0.5, x)
    @test keeps(form(object_statement), [6.0, 6.0], 1.0, x)
    @test keeps(form(constant_statement), 3.0, x)
    @test keeps(form(back_statement), 1.0, x)
    @test keeps(form(shared_rows), 27.0, x)
    # Also in a long list, and without a type that Julia cannot tell.
    for n in (3, 40)
        rows = [k % 3 == 0 ? x : [k, 1.0, 2.0] for k in 1:n]
        copied = @inferred ReactiveKernels._owned_copy(rows)
        @test copied == rows && !any(k -> copied[k] === rows[k], 1:n)
        @test all(((i, j),) -> (copied[i] === copied[j]) == (rows[i] === rows[j]), Iterators.product(1:n, 1:n))
    end
    @test keeps(form(shared_rows; type_stability = :error), 27.0, x)
    @test keeps(form(branch_statement), 1.0, x)
    @test keeps(form(maybe_statement), 1.0, x)
    @test keeps(form(index_statement), 1.0, x, 2)
    @test keeps(form(dotted_name), by_dotted_name(copy(x)), x)
    @test keeps(form(dotted_statement), 1.5, x)
    @test keeps(form(dotted_julia), normalizes(copy(x)), x)
    for k in (long_maker, short_maker, named_maker, each_maker, listed_maker, pair_maker, record_maker, its_keyword)
        @test keeps(form(k), 1.0, x)
    end
    @test keeps(form(makers_called), 3.0, x)
    @test keeps(form(its_needed_keyword), 4.0, x) && keeps(form(its_typed_keyword), 4.0, x)
    @test keeps(form(read_by_record), 2.0, x) && keeps(form(read_by_closure), 1.0, x)
    @test warm_bytes(form(read_by_record), x) <= warm_bytes(by_own_copy, x)
    @test warm_bytes(form(read_by_closure), x) <= warm_bytes(own_first_entry_sum, x)
    s = Any[0.0, 0.0]
    s[2] = s
    @test form(holds_itself)(s) == 2.0 && s[1] == 0.0 && s[2] === s
    @test keeps(form(reads_by_closure), reads_by_hand(x), x)
    @test warm_bytes(form(reads_by_closure), x) <= warm_bytes(reads_by_hand, x)
    @test keeps(form(options_read), 5.0, x)
    @test keeps(form(crowd_read), crowd_reads(x), x)
    @test warm_bytes(form(options_read), x) <= warm_bytes(with_options, x)
    @test warm_bytes(form(crowd_read), x) <= warm_bytes(crowd_reads, x)
end
@testset "a function that outlives the place that made it: $name" for (name, form) in FORMS
    x = [1.0, 2.0]
    @test keeps(form(let_makes), out_of_let(copy(x)), x)
    @test keeps(form(call_makes), out_of_call(copy(x)), x)
    @test keeps(form(loop_makes), out_of_loop(copy(x)), x)
    @test keeps(form(apart_makes), out_of_apart(copy(x)), x)
end
@testset "a record's kept copy" begin
    x = [3.0, 1.0, 2.0]
    @test warm_bytes(prepare_nonallocating(record_array), (; x)) == 0
    @test warm_bytes(prepare_nonallocating(record_view), (; x = view(x, 1:3))) == 0
    @test warm_bytes(prepare_nonallocating(of_view), view(x, 1:3)) == 0
    @test warm_bytes(prepare_nonallocating(cells_of_view), view(x, 1:3), [1.0, 10.0]) == 0
end

@testset "a called function that writes its argument: $name" for (name, form) in FORMS
    x = [3.0, 1.0, 2.0]
    @test keeps(form(named_field), (106.0, 6.0), x)
    @test keeps(form(nested_rows), (106.0, 6.0), x)
    @test keeps(form(helper), (106.0, 6.0), x)
    @test keeps(form(read_first), (106.0, 6.0), x)
    @test keeps(form(nested), (107.0, 6.0), x)
    @test keeps(form(returned), 18.0, x)
    @test keeps(form(viewed), (3.0, 6.0), x)
    @test keeps(form(sorted), 103.0, x)
    @test keeps(form(by_name), (106.0, 6.0), x)
    @test keeps(form(own_text), (12.0, 6.0), x)
    @test keeps(form(field), (106.0, 6.0), Holder(copy(x), 3))
    @test keeps(form(computed), (112.0, 12.0), x)
end

@testset "a kept copy allocates nothing on a warm call" begin
    x = [3.0, 1.0, 2.0]
    for k in (helper, read_first, nested, viewed, by_name, computed)
        @test warm_bytes(prepare_nonallocating(k), x) == 0
    end
    @test warm_bytes(prepare_nonallocating(field), Holder(copy(x), 3)) == 0
    # The kept copy follows the length of the input.
    k = prepare_nonallocating(helper)
    @test k(x) == (106.0, 6.0) && k([1.0, 2.0]) == (103.0, 3.0) && k(ones(5)) == (105.0, 5.0)
end

# --- cells ------------------------------------------------------------------

@kernel cell(x::V, v::V) = begin
    y::V = plate(v, Ref(x)) do vi, xs
        bump(xs, vi)
    end
end
@kernel cell_copy(x::V, v::V) = begin
    y::V = plate(v, Ref(x)) do vi, xs
        bump(copy(xs), vi)
    end
end
@kernel cell_copy_statement(x::V, v::V) = begin
    y::V = plate(v, Ref(x)) do vi, xs
        c = copy(xs)
        bump(c, vi)
    end
end
@kernel steps(x::V, v::V) = begin
    y::V = scan(v, Ref(x); init = 0.0) do carry, vi, xs
        next = carry + bump(xs, vi)
        (next, next)
    end
end
@kernel steps_copy_statement(x::V, v::V) = begin
    y::V = scan(v, Ref(x); init = 0.0) do carry, vi, xs
        c = copy(xs)
        next = carry + bump(c, vi)
        (next, next)
    end
end
@kernel steps_named(x::V, v::V) = begin
    y::V = scan(v, Ref(x); init = 0.0) do carry, vi, xs
        next = carry + vi * squares_of(xs)
        next, next
    end
end

@testset "each cell reads its inputs as they were: $name" for (name, form) in FORMS
    x, v = [3.0, 1.0, 2.0], [1.0, 10.0, 100.0]
    cells = 6.0 .+ v
    @test keeps(form(cell), cells, x, v)
    @test keeps(form(cell_copy), cells, x, v)
    @test keeps(form(cell_copy_statement), cells, x, v)
    @test keeps(form(cell_sum), sum(cells), x, v)
    @test keeps(form(steps), cumsum(cells), x, v)
    @test keeps(form(steps_copy_statement), cumsum(cells), x, v)
    @test keeps(form(steps_named), 14.0 .* cumsum(v), x, v)
end
# A plate lowered as a dotted call still isolates its cells.
@kernel lazy_cells(x::V, v::V, a::Float64) = begin
    arm::Float64 = a > 0 ? sum(plate(v) do vi; bump(x, vi); end) : 0.0
    turns::Float64 = begin
        s = 0.0
        for i in 1:2
            s += sum(plate(v) do vi; bump(x, vi); end)
        end
        s
    end
    called::Float64 = begin
        g(w) = sum(plate(w) do vi; bump(x, vi); end)
        g(v)
    end
    t::Float64 = sum(x)
    return arm, turns, called, t
end
@kernel lazy_cells_ref(x::V, v::V, a::Float64) = begin
    arm::Float64 = a > 0 ? sum(plate(v, Ref(x)) do vi, xs; bump(xs, vi); end) : 0.0
    t::Float64 = sum(x)
    return arm, t
end
@kernel lazy_cells_copy(x::V, v::V, a::Float64) = begin
    arm::Float64 = a > 0 ? sum(plate(v) do vi; bump(copy(x), vi); end) : 0.0
    turns::Float64 = begin
        s = 0.0
        for i in 1:2
            s += sum(plate(v) do vi; bump(copy(x), vi); end)
        end
        s
    end
    called::Float64 = begin
        g(w) = sum(plate(w) do vi; bump(copy(x), vi); end)
        g(v)
    end
    t::Float64 = sum(x)
    return arm, turns, called, t
end
@testset "a child called with keywords, defaults, a splat or a do block: $name" for (name, form) in FORMS
    @testset "$how" for (how, k) in pairs(CHILD_CALLS)
        @test keeps(form(k), (106.0, 6.0), [3.0, 1.0, 2.0])
    end
    @test keeps(form(called_cells), (129.0, 6.0), [3.0, 1.0, 2.0], [1.0, 10.0, 100.0])
end
@testset "a default that writes into an argument: $name" for (name, form) in FORMS
    x = [3.0, 1.0, 2.0]
    for k in (default_writes, keyword_default_writes, child_default_writes)
        @test keeps(form(k), (106.0, 112.0, 6.0), x)
    end
    @test keeps(form(child_default_arm), (224.0, 6.0), x)
    @test keeps(form(default_with(100.0)), (106.0, 6.0), x)
    @test keeps(form(default_reads), (6.0, 12.0), x)
end
@testset "a default is copied for only where it writes" begin
    copied(k) = map(f -> f isa ReactiveKernels._OwnedFunction, getfield(k, :call_signature).defaults)
    @test copied(default_writes) == (false, true, false)
    @test copied(default_reads) == (false, false)
end
@testset "a plate that its statement does not always run: $name" for (name, form) in FORMS
    x, v = [3.0, 1.0, 2.0], [1.0, 10.0, 100.0]
    k = form(lazy_cells)
    @test keeps(k, (129.0, 258.0, 129.0, 6.0), x, v, 1.0)
    @test keeps(k, (0.0, 258.0, 129.0, 6.0), x, v, -1.0)
    by_ref = form(lazy_cells_ref)
    @test keeps(by_ref, (129.0, 6.0), x, v, 1.0)
    @test keeps(by_ref, (0.0, 0.0), Float64[], v, -1.0)
    @test keeps(form(lazy_cells_copy), (129.0, 258.0, 129.0, 6.0), x, v, 1.0)
end
@testset "cells keep one copy" begin
    x, v = [3.0, 1.0, 2.0], [1.0, 10.0, 100.0]
    for k in (cell, cell_copy, cell_copy_statement, cell_sum, steps, steps_named)
        @test warm_bytes(prepare_nonallocating(k), x, v) == 0
    end
end

# --- branches, bound data, batches, state -----------------------------------

@kernel chosen(flag::Bool, x::V) = begin
    s::Float64 = flag ? bump(x, 100.0) : 0.0
    t::Float64 = sum(x)
    return s, t
end
@testset "a branch that is not taken copies nothing: $name" for (name, form) in FORMS
    x = collect(1.0:1000.0)
    k = form(chosen)
    @test keeps(k, (sum(x) + 100.0, sum(x)), true, x)
    @test keeps(k, (0.0, sum(x)), false, x)
    @test warm_bytes(k, false, x) == 0
end

@kernel with_data(x::V, d::V) = begin
    s::Float64 = bump(d, 100.0) + sum(x)
end
@kernel with_data_copy(x::V, d::V) = begin
    s::Float64 = bump(copy(d), sum(x))
end
# The copy within a tuple, a dotted call, a keyword and a branch.
@kernel with_data_tuple(x::V, d::V) = begin
    s::Float64 = first_of_two((copy(d), 2.0), sum(x))
end
@kernel with_data_dotted(x::V, d::V) = begin
    s::Float64 = sum(bump.(Ref(copy(d)), x))
end
@kernel with_data_keyword(x::V, d::V) = begin
    s::Float64 = add_into(sum(x); into = copy(d))
end
@kernel with_data_branch(x::V, d::V) = begin
    s::Float64 = x[1] > 0 ? bump(copy(d), sum(x)) : 0.0
end
@kernel with_data_value(x::V, d::V) = begin
    c::V = copy(d)
    s::Float64 = bump(c, sum(x))
end
@testset "bound data stay as they were" begin
    x = [3.0, 1.0, 2.0]
    for form in (prepare, prepare_nonallocating)
        d = [1.0, 2.0]
        @test keeps(form(with_data; bound = (; d)), 109.0, x)
        @test keeps(form(with_data_copy; bound = (; d)), 9.0, x)
        @test keeps(form(with_data_value; bound = (; d)), 9.0, x)
        @test keeps(form(with_data_tuple; bound = (; d)), 10.0, x)
        @test keeps(form(with_data_dotted; bound = (; d)), 22.0, x)
        @test keeps(form(with_data_keyword; bound = (; d)), 9.0, x)
        @test keeps(form(with_data_branch; bound = (; d)), 9.0, x)
        @test d == [1.0, 2.0]
    end
end

@testset "work on bound data stays at preparation: $name" for (name, form) in FORMS
    A, x = [1.0 0.0; 0.0 1.0], [1.0, 2.0]
    for (k, expected) in ((beside_own_array, 3.0 + exp(0.5)), (beside_copy, 4.0 + exp(0.5)),
                          (beside_copy_in_branch, 4.0 + exp(0.5)))
        prepared = form(k; bound = (; n = 0.5))
        COSTLY[] = 0
        @test keeps(prepared, expected, A, x)
        if k === beside_copy_in_branch
            @test keeps(prepared, 0.0, A, [-1.0, 2.0])
        end
        @test COSTLY[] == 0
    end
end

@testset "a kept copy follows which arrays are one" begin
    into, copied = ReactiveKernels._owned_into, ReactiveKernels._owned_copy
    a, b = [1.0, 2.0], [3.0, 4.0]
    once = copied((a, a))
    @test once == (a, a) && once[1] === once[2]
    two = into(once, (a, b))
    @test two == (a, b) && two[1] !== two[2]
    again = into(two, (b, b))
    @test again == (b, b) && again[1] === again[2]
    @test all(z -> z !== a && z !== b, (once..., two..., again...))
    # Two equal views are the same entries of one array.
    c = [1.0, 2.0, 3.0, 4.0]
    left, right = view(c, 1:2), view(c, 3:4)
    once = copied((left, left))
    @test once == (left, left) && once[1] === once[2]
    once[1][1] = 7.0
    @test once[2][1] == 7.0 && c == [1.0, 2.0, 3.0, 4.0]
    two = into(once, (left, right))
    @test two == (left, right) && !Base.mightalias(two...)
    again = into(two, (right, right))
    @test again == (right, right) && again[1] === again[2] && !Base.mightalias(again[1], c)
end

@testset "positions of a batch share no copy" begin
    k = prepare_batched(with_data_copy; batched = (:x,))
    X, d = [3.0 1.0; 1.0 1.0; 2.0 1.0], [1.0, 2.0]
    @test vec(collect(k(X, d))) == [9.0, 6.0]
    @test vec(collect(k(X, d))) == [9.0, 6.0]
    @test d == [1.0, 2.0]
end

@testset "a reactive state keeps its values" begin
    for form in (prepare_reactive, prepare_reactive_nonallocating)
        x = [3.0, 1.0, 2.0]
        state = form(computed; have = (:x,), want = (:s, :t))(x)
        @test (get!(state, statevalue(state, computed.s)), get!(state, statevalue(state, computed.t))) == (112.0, 12.0)
        @test x == [3.0, 1.0, 2.0] && get!(state, statevalue(state, computed.c)) == [6.0, 2.0, 4.0]
        # The step that writes reads the state's own input.
        state = form(helper; have = (:x,), want = (:s, :t))(x)
        @test (get!(state, statevalue(state, helper.s)), get!(state, statevalue(state, helper.t))) == (106.0, 6.0)
        @test x == [3.0, 1.0, 2.0] && get!(state, statevalue(state, helper.x)) == x
    end
end

@testset "an object's value called in Julia" begin
    x, shift = [3.0, 1.0, 2.0], [1.0, 2.0]
    value = noting(shift)
    @test keeps(x -> value.noted(x), 10.0, x) && shift == [1.0, 2.0]
    @test keeps(x -> value.noted_later(x), 10.0, x)
    @test keeps(x -> value.noted_picked(x), 10.0, x)
    @test keeps(x -> value.noted_macro(x), 10.0, x)
end

@testset "defined and prepared in one call" begin
    k = prepared_at_once()
    # The call sees a helper that is newer than this block, on Julia 1.12 and later too.
    @test Base.invokelatest(keeps, k, 7.0, [3.0, 1.0, 2.0])
end

@testset "a procedure's meaning is by value" begin
    x = [3.0, 1.0, 2.0]
    for callee in (FunctionCallee(:outer, outer), KernelCallee(begin
            @kernel one(x::V) = begin
                s::Float64 = outer(x)
            end
        end))
        p = Procedure(:p; inputs = [:x => V], outputs = (:s,), body = [Call(:s, callee, :x)])
        @test keeps(x -> interpret(p, x), 107.0, x)
        @test keeps(prepare(KernelSpec(p)), 107.0, x)
        @test keeps(prepare_nonallocating(p), 107.0, x)
    end
    # A later step reads the value as it was, and so does each slice of a mapped
    # call: of one that returns a number, and of one that returns two.
    total, plus = FunctionCallee(:sum, sum), FunctionCallee(:plus, +)
    for callee in (FunctionCallee(:outer, outer), KernelCallee(helper; want = :s, name = :helper))
        p = Procedure(:p; inputs = [:x => V], outputs = (:u,),
            body = [Call(:s, callee, :x), Call(:t, total, :x), Call(:u, plus, (:s, :t))])
        expected = 112.0 + (callee isa FunctionCallee)
        for run in (x -> interpret(p, x), prepare(KernelSpec(p)), prepare_nonallocating(p))
            @test keeps(run, expected, x)
        end
    end
    # Each number of arguments may be another method.
    both = FunctionCallee(:touched, touched)
    p = Procedure(:p; inputs = [:x => V], outputs = (:u,), body = [Call(:s, both, :x), Call(:u, both, (:x, :s))])
    for run in (x -> interpret(p, x), prepare(KernelSpec(p)), prepare_nonallocating(p))
        @test keeps(run, 9.0, x)
    end
    rows = [[3.0, 1.0], [2.0, 4.0]]
    p = Procedure(:p; inputs = [:rows => Vector{V}], outputs = (:u,),
                  body = [Call(:s, FunctionCallee(:clears_row, clears_row), :rows),
        Call(:t, FunctionCallee(:all_rows, all_rows), :rows), Call(:u, plus, (:s, :t))])
    for run in (rows -> interpret(p, rows), prepare(KernelSpec(p)))
        @test keeps(run, 11.0, rows)
    end
    # Also where the written input is bound.
    p = Procedure(:p; inputs = [:x => V, :by => Float64], outputs = (:u,),
        body = [Call(:s, FunctionCallee(:raised, raised), (:x, :by)), Call(:t, total, :x), Call(:u, plus, (:s, :t))])
    bound = copy(x)
    for run in (prepare(KernelSpec(p); bound = (; x = bound)), prepare_nonallocating(KernelSpec(p); bound = (; x = bound)))
        @test keeps(run, 112.0, 100.0) && bound == x
    end
    p = Procedure(:p; inputs = [:m => Matrix{Float64}, :w => V], outputs = (:r,),
        body = [Call(:r, Mapped(FunctionCallee(:row_total, row_total); mapped = (true, false)), (:m, :w))])
    for run in ((m, w) -> interpret(p, m, w), prepare(KernelSpec(p)), prepare_nonallocating(p))
        @test keeps(run, [12.0, 14.0], [1.0 3.0; 2.0 4.0], [1.0, 10.0])
    end
    p = Procedure(:p; inputs = [:m => Matrix{Float64}, :w => V], outputs = (:r,),
        body = [Call(:r, Mapped(FunctionCallee(:row_stats, row_stats); mapped = (true, false)), (:m, :w))])
    m, w = [1.0 3.0; 2.0 4.0], [1.0, 10.0]
    for run in ((m, w) -> interpret(p, m, w), prepare(KernelSpec(p)), prepare_nonallocating(p))
        @test keeps(run, ([3.0, 7.0], [12.0, 14.0]), m, w)
    end
end

# The derivative is that of the values as given.
@testset "reverse derivatives: $name" for (name, form) in FORMS
    values = [1.0, 2.0, 4.0]
    slope = prepare_ad(form(repeated_input), AutoEnzyme(), values; active = :x)
    @test ad_value_and_gradient(slope, values) == (6.0, [0.0, 1.0, 1.0])
    @test values == [1.0, 2.0, 4.0]
    x, v = [3.0, 1.0, 2.0], [1.0, 10.0, 100.0]
    @test keeps(form(squares_step), (20.0, [7.0, 3.0, 5.0]), x)
    @test keeps(form(cells_step), (129.0, [3.0, 3.0, 3.0]), x, v)
    @test keeps(form(calls_rule), 20.0, x)
    @test keeps(form(cells_rule), 14.0 .* v, x, v)
    @test keeps(form(rule_step), (20.0, [7.0, 3.0, 5.0]), x)
end

@testset "the derivative by another argument than the written one: $name" for (name, form) in FORMS
    x = [1.0, 2.0]
    # As in `test_nonallocating_ad.jl`: with registered Enzyme on Julia 1.11 and later,
    # the gradient allocates, also of a kernel that writes only into its own array.
    zero_bytes = VERSION < v"1.11-" || isdefined(Enzyme, :require_dogfood_repairs)
    for k in (bump_value, bump_result, bump_copy, bump_made)
        bound = prepare_ad(form(k; bound = (; x)), AutoEnzyme(), 1.0; active = :v)
        @test all(ad_value_and_gradient(bound, 1.0) == (8.0, 6.0) for _ in 1:3)
        given = prepare_ad(form(k), AutoEnzyme(), x, 1.0; active = :v)
        @test all(ad_value_and_gradient(given, x, 1.0) == (8.0, 6.0) for _ in 1:3)
        if form === prepare_nonallocating && zero_bytes
            @test slope_bytes(given, x, 1.0) == 0
        elseif form === prepare_nonallocating
            @test_skip slope_bytes(given, x, 1.0) == 0
        end
        @test x == [1.0, 2.0]
    end
end
# --- what stays as it is ----------------------------------------------------

@kernel plain(x::V) = begin
    a::V = exp.(x)
    s::Float64 = reads_only(a) + own_copy_first(x)
end
@kernel plain_loop(x::V) = begin
    s::Float64 = fills_own(x)
end
@kernel made_for_one_call(x::V) = begin
    c::V = 2.0 .* x
    s::Float64 = bump(c, 1.0)
end
@kernel reads_by_broadcast(x::V, i::Float64) = begin
    s::Float64 = broadcast_over_number(x, i)
end
@kernel reads_by_map(x::V, i::Float64) = begin
    s::Float64 = map_over_number(x, i)
end
@kernel reads_in_loop(x::V, i::Float64) = begin
    s::Float64 = dots_over_numbers(x, i)
end
@kernel reads_directly(x::V, i::Float64) = begin
    y::V = broadcast(pick_other, i, Ref(x))
    s::Float64 = sum(y)
end
@kernel sums_of_entries(x::V) = begin
    r::V = sum.(2 * pick_other.(1, Ref(x)))
end
@testset "a kernel that only reads, called with other arrays" begin
    @test keeps(prepare(sums_of_entries), [2.0, 4.0], [1.0, 2.0])
    @test keeps(prepare_nonallocating(sums_of_entries), [2.0, 4.0], [1.0, 2.0])
    for k in (reads_by_broadcast, reads_by_map, reads_in_loop, reads_directly), form in (prepare, prepare_nonallocating)
        call = form(k)
        for x in ([3.0, 1.0, 2.0], [10.0, 20.0, 30.0], [5.0, 6.0])
            @test keeps(call, sum(x), x, 1.0)
        end
    end
end
@testset "a kernel without such a call keeps its program" begin
    x = [3.0, 1.0, 2.0]
    p = plan(plain)
    @test ReactiveKernels._owned_inputs(p) === p
    @test !occursin("_owned_copy", string(code_expr(prepare(plain))))
    @test keeps(prepare(plain), exp(1.0) + exp(2.0) + 3.0, x)
    p = plan(plain_loop)
    @test ReactiveKernels._owned_inputs(p) === p
    @test keeps(prepare(plain_loop), fills_own(x), x)
    for reader in (by_held_reader, by_held_recorded_bang, by_held_copyto)
        p = plan(reader)
        @test ReactiveKernels._owned_inputs(p) === p
        @test keeps(prepare(reader), 7.0, x)
    end
    # Nor does a procedure copy for it.
    called = Procedure(:p; inputs = [:x => V], outputs = :s, body = [Call(:s, FunctionCallee(:fills_own, fills_own), :x)])
    @test only(callables(called)) === fills_own
    # An array made for the one call that writes into it is that call's own.
    @test !occursin("_owned_copy", string(code_expr(prepare(made_for_one_call))))
    @test keeps(prepare(made_for_one_call), 13.0, x)
end

@testset "an array made by its type copies no size: $name" for (name, form) in FORMS
    x = [0.5, 0.0, 0.5]
    @testset "$made" for (made, k) in READ_BY_TYPE
        @test !occursin("_owned_copy", string(code_expr(prepare(k))))
        @test keeps(form(k), 1.0, x, 3)
    end
    @test keeps(form(by_entry), 3.0, [[3.0, 1.0], [4.0]], 2)
    for k in (by_stored, by_shared, by_renamed)
        @test keeps(form(k), k === by_stored ? 1.0 : 3.0, [3.0, 1.0], 2)
    end
    @testset "an author's constructor: $made" for (made, x, k) in KEPT_BY_ANOTHER
        @test keeps(form(k), 1.0, deepcopy(x)) broken = made == "Vector(x), x::Any"
    end
end

@kernel draws(rng::MersenneTwister, z::V) = begin
    y::V = draws_in(rng, z)
end
@testset "a generator is not copied: $name" for (name, form) in FORMS
    k = form(draws)
    rng, z = MersenneTwister(1), zeros(3)
    reference = MersenneTwister(1)
    @test copy(k(rng, z)) == randn(reference, 3)
    @test copy(k(rng, z)) == randn(reference, 3)
    @test z == zeros(3)
end

@testset "reading a kernel leaves the names of its module free: $name" for (name, form) in FORMS
    m = Module(:Reads)
    Core.eval(m, :(using ReactiveKernels))
    Core.eval(m, :(const Exporting = $Exporting; using .Exporting))
    Core.eval(m, :(@traceable clears(entry) = (lower = entry[1]; entry[1] = 0.0; lower)))
    k = Core.eval(m, :(@kernel reads(upper::Vector{Float64}) = begin
        total::Float64 = clears(upper)
        rest::Float64 = (lower = sum(upper); lower + total)
        return rest
    end))
    x = [3.0, 1.0]
    @test Base.invokelatest(Base.invokelatest(form, k), x) == 7.0 && x == [3.0, 1.0]
    for n in (:lower, :upper, :entry, :total)
        Core.eval(m, :($n = 0.5))
        @test Base.invokelatest(getglobal, m, n) == 0.5
    end
end

end # inputs stay as they are

end # module
