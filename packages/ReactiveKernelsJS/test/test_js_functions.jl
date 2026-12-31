module TestJSFunctions

# `js_source` of the Base idioms plain helpers use over a window of a series:
# comparison predicates (`==(x)`, `>=(x)`, …) given to the functions that take
# one, `findfirst`/`findlast`, `sum`/`maximum`/`minimum` with a function,
# `x[a:b]`, `collect`, one element of a range (`r[i]`, `r[end]`), and `merge`
# of named tuples. Each module is checked in Node against the native kernel,
# errors included.

using ReactiveKernels
import ReactiveKernelsJS
using Test

const NODE = ReactiveKernelsJS.default_node() !== nothing

# Named tuples: overriding a field, several tuples, Julia's field order (the
# first tuple's names, then each later one's new names; later values win).
js_override(a, b) = merge((; a = 1.0, b), (; a))
js_sumfields(t) = t.a + t.b
js_merge3(a, b, c) = merge((; a, b), (; c, a = 2a), (; b = c))
js_merged_first(a, b, c) = ((h, _, _) = js_merge3(a, b, c); h)
js_merged_last(a, b, c) = ((_, _, t) = js_merge3(a, b, c); t)
js_merged_b(a, b, c) = js_merge3(a, b, c).b

@kernel js_fn_merge(a, b, c) = begin
    total = js_sumfields(js_override(a, b))
    head = js_merged_first(a, b, c)
    tail = js_merged_last(a, b, c)
    middle = js_merged_b(a, b, c)
    return total
end

# Calls that give a value known without them, and are run for their error: one that is
# handed splatted arguments, by a function that returns it or by a local; one whose
# arguments are a tuple computed at run time; and one that names its method.
js_sized(x, n) = (length(x) == n || throw(DimensionMismatch("`x` has the wrong length")); nothing)
js_splatted(f::F, xs...) where {F} = f(xs...)
js_marked(x, n) = (js_sized(x, n); 1.0)
js_named(x, n) = invoke(js_marked, Tuple{Any,Any}, x, n)
js_in_a_local(x, n) = (args = (x, n); r = js_marked(args...); r)
js_ends(x) = (x[1], x[end])
js_ordered(a, b) = (a <= b || throw(DomainError(a, "not in order")); 2.0)
js_of_a_tuple(x, n) = js_ordered(js_ends(x)...) + 0 * n
js_by_name(f::F, x, n) where {F} = (f(x, n); sum(x))
js_returned(x, n) = js_splatted(js_sized, x, n)
@kernel js_fn_returned(x::Vector{Float64}, n::Int) = begin
    y::Float64 = js_by_name(js_returned, x, n)
end
@kernel js_fn_marked(x::Vector{Float64}, n::Int) = begin
    y::Float64 = sum(x) * js_splatted(js_marked, x, n)
end
@kernel js_fn_named(x::Vector{Float64}, n::Int) = begin
    y::Float64 = sum(x) * js_named(x, n)
end
@kernel js_fn_in_a_local(x::Vector{Float64}, n::Int) = begin
    y::Float64 = sum(x) * js_in_a_local(x, n)
end
@kernel js_fn_of_a_tuple(x::Vector{Float64}, n::Int) = begin
    y::Float64 = js_of_a_tuple(x, n)
end

# Helpers that call themselves: with larger types at every call, over an array
# and over a view; with the same types; with a tuple that loses an entry; and
# with a position that counts up to the tuple's length.
js_nest(x, acc, n) = n == 0 ? sum(x) : js_nest(x, (n, acc), n - 1)
@kernel js_fn_nest(x::Vector{Float64}) = begin
    total::Float64 = js_nest(x, (), 2)
end
@kernel js_fn_nest_view(x::Vector{Float64}, n::Int) = begin
    total::Float64 = js_nest(view(x, 1:2), (), n)
end
js_countdown(x, n) = n == 0 ? x : js_countdown(2.0 * x, n - 1)
@kernel js_fn_countdown(x::Float64) = begin
    total::Float64 = js_countdown(x, 5)
end
js_apart(x, t::Tuple{}) = x
js_apart(x, t::Tuple) = first(t) * js_apart(x, Base.tail(t)) + 1.0
@kernel js_fn_apart(x::Float64) = begin
    total::Float64 = js_apart(x, (1.0, 2.0, 3.0, 4.0, 5.0))
end
js_from(t::NTuple{N,Float64}, ::Val{N}) where {N} = t[N]
# Julia infers no type for a walk that counts up in `Val`, so the call states it.
js_from(t::NTuple{N,Float64}, ::Val{K}) where {N,K} = t[K] - js_from(t, Val(K + 1))::Float64
@kernel js_fn_positions(x::Float64) = begin
    entries = ntuple(i -> x * i, Val(40))
    total::Float64 = js_from(entries, Val(1))
end
# A `plate` in an arm of a branch, in a loop, and in the cell of another one there.
@kernel js_fn_lazy_plates(x::Vector{Float64}, a::Float64, n::Int) = begin
    asked = a > 0 ? sum(plate(x) do v
        w = v * a
        w + 1.0
    end) : 0.0
    counted = let s = 0.0
        for k in 1:n
            s += sum(plate(x, a) do v, b
                v * b + k
            end)
        end
        s
    end
    within::Float64 = a > 0 ? sum(plate(x) do v
        sum(plate(x) do u
            u * v * a
        end)
    end) : -1.0
end

# Two arrays built and reduced in one expression: the first sum is still
# pending where the second array's loop starts.
js_two_sums(x) = sum((v -> 2.0 * v).(x)) + sum(map(v -> v * v, x))
@kernel js_fn_two_sums(x::Vector{Float64}, a::Float64) = begin
    built = sum([2.0 * v for v in x]) * a + sum([v * v for v in x])
    total = built + js_two_sums(x)
end

# Searching: a key's position or an `ArgumentError`, the last element below a
# level, the first `true`, and positions in a range with runtime bounds.
function js_lookup(key, keys, values)
    k = findfirst(==(key), keys)
    k === nothing && throw(ArgumentError("the data do not cover the chosen key"))
    return values[k]
end
function js_last_below(x, level)
    k = findlast(<(level), x)
    return isnothing(k) ? 0 : k
end
js_first_true(b) = (k = findfirst(b); k === nothing ? -1 : k)
js_last_true(b) = (k = findlast(b); k === nothing ? -1 : k)
js_first_reaching(n, c) = (k = findfirst(>=(c), 3:n); k === nothing ? 0 : k)
js_last_unequal(n, c) = (k = findlast(!=(c), 1:n); k === nothing ? 0 : k)
js_first_same(x, v) = (k = findfirst(isequal(v), x); k === nothing ? 0 : k)

@kernel js_fn_find(key, keys, values, x, level, b, n, c) = begin
    found = js_lookup(key, keys, values)
    below = js_last_below(x, level)
    first_true = js_first_true(b)
    last_true = js_last_true(b)
    reaching = js_first_reaching(n, c)
    unequal = js_last_unequal(n, c)
    same = js_first_same(x, level)
    return found
end

# Predicates given to `count`, `any`, `all` and `filter`.
js_at_least(x, level) = count(>=(level), x)
js_above(x, level) = count(>(level), x)
js_any_equal(x, v) = any(==(v), x)
js_all_below(x, c) = all(<(c), x)
js_all_at_most(x, c) = all(<=(c), x)
js_n_unequal(x, v) = count(!=(v), x)
js_n_nan(x) = count(isequal(NaN), x)
js_equal_to(x, v) = filter(==(v), x)

@kernel js_fn_predicates(x, level) = begin
    at_least = js_at_least(x, level)
    above = js_above(x, level)
    any_equal = js_any_equal(x, level)
    all_below = js_all_below(x, level)
    all_at_most = js_all_at_most(x, level)
    unequal = js_n_unequal(x, level)
    nans = js_n_nan(x)
    equal = js_equal_to(x, level)
    return at_least
end

# Reductions with a function first: Base's own functions, closures with and
# without captured values, `Bool`-valued functions, and a range source.
js_rms(x, y) = sqrt(sum(abs2, x .- y) / length(x))
js_twice(x) = sum(v -> 2v, x)
js_scaled(x, c) = sum(v -> v * c, x)
js_nan_total(x) = sum(isnan, x)
js_largest_size(x) = maximum(abs, x)
js_least_offset(x, c) = minimum(v -> v - c, x)
js_any_nan(x) = maximum(isnan, x)
js_all_nan(x) = minimum(isnan, x)
js_squares_to(n) = sum(abs2, 1:n)

@kernel js_fn_reductions(x, y, c) = begin
    rms = js_rms(x, y)
    twice = js_twice(x)
    scaled = js_scaled(x, c)
    nan_total = js_nan_total(x)
    largest_size = js_largest_size(x)
    least_offset = js_least_offset(x, c)
    any_nan = js_any_nan(x)
    all_nan = js_all_nan(x)
    return rms
end
@kernel js_fn_range_reduction(n) = begin
    squares = js_squares_to(n)
    return squares
end

# Windows and copies.
js_window(x, from, to) = x[from:to]
js_head(x) = x[1:2]
js_positions(from, to) = collect(from:to)
js_copy(x) = collect(x)
js_window_sum(x, from, to) = sum(x[from:to])

@kernel js_fn_windows(x, from, to) = begin
    window = js_window(x, from, to)
    head = js_head(x)
    positions = js_positions(from, to)
    copied = js_copy(x)
    window_sum = js_window_sum(x, from, to)
    return window
end

# One element of a range: at a position computed at run time, the first, the
# last and the one before it. The range is a recipe's value that a helper
# returns, a helper's own `a:b` or `a:s:b`, a vector's index range, a range
# written out in a helper, and a range bound at preparation.
js_bounds(a, b) = a:b
js_before_last(a, b) = (a:b)[end - 1]
@kernel js_fn_range_elements(x, a, b, i) = begin
    span = js_bounds(a, b)
    head = x[span[1]]
    at = span[i]
    ends = span[begin] + span[end]
    before_last = js_before_last(a, b)
    return head
end

js_step_at(a, s, b, i) = (a:s:b)[i]
js_step_last(a, s, b) = (a:s:b)[end]
@kernel js_fn_step_elements(a, s, b, i) = begin
    at = js_step_at(a, s, b, i)
    last_one = js_step_last(a, s, b)
    return at
end

js_index_at(x, i) = eachindex(x)[i]
js_axis_last(x) = axes(x, 1)[end]
js_fixed_at(i) = (3:9)[i]
js_fixed_step_at(i) = (10:-3:1)[i]
js_fixed_second() = (3:9)[2]
@kernel js_fn_index_elements(x, i) = begin
    index = js_index_at(x, i)
    axis_last = js_axis_last(x)
    fixed = js_fixed_at(i)
    fixed_step = js_fixed_step_at(i)
    second = js_fixed_second()
    return index
end

@kernel js_fn_bound_element(x, window, i) = begin
    picked = x[window[i]] + window[end]
    return picked
end

# A predicate that is not a `Bool`.
js_truthy_search(x) = findfirst(v -> v, x)
@kernel js_fn_truthy(x) = begin
    k = js_truthy_search(x)
    return k
end

const V = Vector{Float64}
const SERIES = [3.0, 12.5, 7.25, 20.0, 1.5, 11.0]
const CASES = [
    (:js_fn_merge, js_fn_merge, (:a, :b, :c), (:total, :head, :tail, :middle), (; a = Float64, b = Float64, c = Float64),
     [(5.0, 2.0, 0.5), (-0.0, NaN, 3.0)]),
    (:js_fn_find, js_fn_find, (:key, :keys, :values, :x, :level, :b, :n, :c),
     (:found, :below, :first_true, :last_true, :reaching, :unequal, :same),
     (; key = Int, keys = Vector{Int}, values = Vector{Int}, x = V, level = Float64, b = Vector{Bool}, n = Int, c = Int),
     [(2020, [2019, 2020, 2021], [10, 20, 30], SERIES, 10.0, [false, true, true, false], 9, 5),
      (2021, [2021, 2021], [7, 8], [NaN, 1.0, NaN], NaN, [true], 2, 1),
      (2019, [2019], [1], Float64[], 0.0, Bool[], 0, 0),
      (2022, [2019, 2020, 2021], [10, 20, 30], SERIES, 10.0, Bool[], 9, 5)]),   # the key is missing
    (:js_fn_predicates, js_fn_predicates, (:x, :level),
     (:at_least, :above, :any_equal, :all_below, :all_at_most, :unequal, :nans, :equal), (; x = V, level = Float64),
     [(SERIES, 11.0), ([NaN, 1.0, NaN, -0.0], 0.0), ([2.0, 2.0], 2.0), (Float64[], 1.0), ([NaN], NaN)]),
    (:js_fn_reductions, js_fn_reductions, (:x, :y, :c),
     (:rms, :twice, :scaled, :nan_total, :largest_size, :least_offset, :any_nan, :all_nan), (; x = V, y = V, c = Float64),
     [(SERIES, reverse(SERIES), 0.5), ([1.0, NaN, -3.0], [0.0, 0.0, 0.0], 2.0), ([-0.0, 0.0], [0.0, -0.0], 0.0),
      ([sin(k) * 10.0^(k % 7) for k in 1:3001], [cos(k) for k in 1:3001], 1.5),
      ([1.0, 2.0], [1.0, 2.0, 3.0], 1.0),  # x .- y: a DimensionMismatch
      (Float64[], Float64[], 1.0)]),  # an empty sum of a closure: Julia's MethodError
    (:js_fn_range_reduction, js_fn_range_reduction, (:n,), (:squares,), (; n = Int), [(10,), (1,), (0,)]),
    (:js_fn_windows, js_fn_windows, (:x, :from, :to), (:window, :head, :positions, :copied, :window_sum),
     (; x = V, from = Int, to = Int),
     [(SERIES, 2, 4), (SERIES, 3, 2), (SERIES, 6, 6), (SERIES, 5, 9),   # 5:9 is out of bounds
      ([1.0], 1, 1)]),                                                   # x[1:2] is out of bounds
    (:js_fn_range_elements, js_fn_range_elements, (:x, :a, :b, :i), (:head, :at, :ends, :before_last),
     (; x = V, a = Int, b = Int, i = Int),
     [(SERIES, 3, 6, 2), (SERIES, 3, 6, 4),
      (SERIES, 5, 9, 5),    # 5:9 runs past the series, and only its elements are read
      (SERIES, 3, 6, 5), (SERIES, 3, 6, 0),   # a position outside the range
      (SERIES, 4, 3, 1),    # an empty range has no first element
      (SERIES, 2, 2, 1),    # nor a one-element range an element before its last
      (SERIES, 7, 9, 1), (SERIES, -1, 2, 2)]),   # the range's first element is outside the series
    (:js_fn_step_elements, js_fn_step_elements, (:a, :s, :b, :i), (:at, :last_one),
     (; a = Int, s = Int, b = Int, i = Int),
     [(1, 2, 10, 5), (10, -3, 1, 4), (4, 3, 4, 1), (-7, 5, 9, 2),
      (1, 2, 10, 6), (10, -3, 1, 5), (10, -3, 1, 0),   # a position outside the range
      (5, 2, 1, 1), (1, -1, 5, 1),                      # empty ranges
      (1, 0, 5, 1)]),                                   # a zero step: Julia's ArgumentError
    (:js_fn_index_elements, js_fn_index_elements, (:x, :i), (:index, :axis_last, :fixed, :fixed_step, :second),
     (; x = V, i = Int),
     [(SERIES, 4), ([1.0], 1),
      (SERIES, 7),      # outside the series' index range
      (SERIES, 5),      # 10:-3:1 has four elements
      (Float64[], 1)]),
    (:js_fn_lazy_plates, js_fn_lazy_plates, (:x, :a, :n), (:asked, :counted, :within), (; x = V, a = Float64, n = Int),
     [([1.0, 2.0], 2.0, 3), ([1.0, 2.0], -2.0, 0), (Float64[], 1.0, 2)]),
]

agree(a::Real, b::Real) = (isnan(a) && isnan(b)) ||
    (iszero(a) ? iszero(b) && signbit(a) == signbit(b) : isapprox(a, b; rtol = 1e-12, atol = 1e-15))
agree(a::Bool, b::Bool) = a === b
agree(a::AbstractVector, b::AbstractVector) = length(a) == length(b) && all(agree.(a, b))
agree(a, b) = false

# The code of one function of a module.
function body(source, name)
    i = findfirst("function " * name * "(", source)
    source[i[1]:findnext("\n}\n", source, i[1])[end]]
end

# Julia's own lowering and code written by a program name what a `throw` gives.
@kernel js_fn_named_throw(x::V, k::Int) = begin
    r = if k == 0
        x[1] * x[2]
    else
        never = throw(DomainError(k))
        never
    end
end

# Vectors of whole numbers and of Bool that a program fills itself.
function js_fn_fill_counts(x, k)
    counts, large, places = zeros(Int, k), zeros(Bool, length(x)), ones(Int, length(x))
    all_small = ones(Bool, k)
    for i in eachindex(x)
        slot = (i - 1) % k + 1
        counts[slot] += 1
        large[i] = x[i] > 1
        places[i] += i
        x[i] > 1 && (all_small[slot] = false)
    end
    (counts, large, places, all_small)
end
@kernel js_fn_counts(x::V, k::Int) = begin
    r = js_fn_fill_counts(x, k)
end

# One arm gives a tuple, the other throws.
@kernel js_fn_pair_or_throw(x::V, k::Int) = begin
    r = begin
        (a, b) = if k == 0
            (x[1], x[2])
        else
            throw(ArgumentError("k"))
        end
        a - b
    end
end
@kernel js_fn_both_or_throw(x::V, k::Int) = begin
    r = begin
        both = if k == 0
            (x[1], x[2])
        else
            throw(ArgumentError("k"))
        end
        both[1] - both[2]
    end
end
@kernel js_fn_throw_or_both(x::V, k::Int) = begin
    r = begin
        both = if k != 0
            throw(ArgumentError("k"))
        else
            (x[1], x[2])
        end
        both[1] - both[2]
    end
end

@testset "js_source of plain-helper idioms" begin
    @testset "Node agrees with native: $name ($vectors)" for (name, k, have, want, types, cases) in CASES,
                                                             vectors in (:array, :float64array)
        source = ReactiveKernels.js_source(k; have, want, types, name)
        if !NODE
            @test_skip "no node on the PATH"
            continue
        end
        native = prepare(k; have, want)
        outcomes = ReactiveKernels.js_run(source, name, cases; vectors)
        for (c, r) in zip(cases, outcomes)
            expected = try
                native(c...)
            catch e
                e
            end
            @test !r.inputs_mutated
            if expected isa Exception
                @test r.julia_error && r.error == string(nameof(typeof(expected)))
            else
                @test r.error === nothing
                r.error === nothing || continue
                @test typeof(r.value) == typeof(expected)
                @test all(agree(expected[j], r.value[j]) for j in eachindex(want))
            end
        end
    end

    @testset "a missing key is native's ArgumentError" begin
        name, k, have, want, types, cases = CASES[2]
        if NODE
            source = ReactiveKernels.js_source(k; have, want = :found, types, name)
            r = only(ReactiveKernels.js_run(source, name, [cases[4]]))
            @test r.julia_error && r.error == "ArgumentError" && r.message == "the data do not cover the chosen key"
        else
            @test_skip "no node on the PATH"
        end
    end

    @testset "a search stops at its match and a predicate is called, not built" begin
        source = ReactiveKernels.js_source(js_fn_find; have = (:key, :keys, :values, :x, :level, :b, :n, :c),
                                           want = :found, types = CASES[2][5])
        lookup = body(source, "js_lookup")
        @test count("for (let", lookup) == 1 && occursin("break ", lookup)
        @test !occursin("Fix2", source)
    end

    @testset "a position outside a range is native's BoundsError, message included" begin
        range_have, range_types = (:x, :a, :b, :i), (; x = V, a = Int, b = Int, i = Int)
        for (k, have, want, types, case) in (
            (js_fn_range_elements, range_have, :at, range_types, (SERIES, 3, 6, 5)),
            (js_fn_range_elements, range_have, :head, range_types, (SERIES, 4, 3, 1)),
            (js_fn_step_elements, (:a, :s, :b, :i), :at, (; a = Int, s = Int, b = Int, i = Int), (10, -3, 1, 5)),
            (js_fn_index_elements, (:x, :i), :index, (; x = V, i = Int), (SERIES, 7)))
            source = ReactiveKernels.js_source(k; have, want, types, name = :element)
            if !NODE
                @test_skip "no node on the PATH"
                continue
            end
            native = prepare(k; have, want)
            expected = try
                native(case...)
            catch e
                e
            end
            @test expected isa BoundsError
            r = only(ReactiveKernels.js_run(source, :element, [case]))
            @test r.julia_error && r.error == "BoundsError"
            @test "BoundsError: " * r.message == sprint(showerror, expected)
        end
    end

    @testset "a range element is computed from the range's ends" begin
        source = ReactiveKernels.js_source(js_fn_range_elements; have = (:x, :a, :b, :i),
                                           want = (:head, :at, :ends, :before_last),
                                           types = (; x = V, a = Int, b = Int, i = Int))
        # no window of the series is checked or copied, and no array is built
        @test !occursin("_rk_window(", source) && !occursin(".slice(", source) && !occursin("Array.from(", source)
        source = ReactiveKernels.js_source(js_fn_index_elements; have = (:x, :i), want = (:fixed, :second),
                                           types = (; x = V, i = Int))
        # a range written out in a helper is read as its two numbers, and its
        # element at a position written out is that number
        @test occursin("_rk_range_at(3, 9, ", body(source, "js_fixed_at"))
        @test !occursin("_rk_range(", source)
        @test occursin("return 4;", body(source, "js_fixed_second"))
    end

    @testset "mapped reductions stream without allocating an intermediate array" begin
        source = ReactiveKernels.js_source(js_fn_reductions; have = (:x, :y, :c),
                                           want = (:rms, :twice, :scaled, :nan_total, :largest_size, :least_offset, :any_nan, :all_nan),
                                           types = (; x = V, y = V, c = Float64))
        for fn in ("js_twice", "js_scaled", "js_nan_total", "js_largest_size",
                   "js_least_offset", "js_any_nan", "js_all_nan")
            @test !occursin("new Array(", body(source, fn))
        end
        # `js_rms` materializes `x .- y` once, then reduces `abs2` over it with no second array.
        @test count("new Array(", body(source, "js_rms")) == 1
    end

    @testset "a pending sum is read after a later array's loop" begin
        source = ReactiveKernels.js_source(js_fn_two_sums; want = :total)
        native = prepare(js_fn_two_sums; want = :total)
        if NODE
            cases = [(Float64[], 0.5), ([1.0, -2.0, 3.0], 0.5)]
            for (c, r) in zip(cases, ReactiveKernels.js_run(source, :kernel, cases))
                @test r.error === nothing
                @test r.value == native(c...)
            end
        else
            @test_skip "Node is needed"
        end
    end

    @testset "a bound range read at a position stays module data" begin
        sources = String[]
        for window in (2:5, 11:40)
            native = prepare(js_fn_bound_element; have = (:x, :window, :i), want = :picked, bound = (; window))
            source = ReactiveKernels.js_source(native; types = (; x = V, i = Int), name = :picked)
            push!(sources, source)
            NODE || continue
            cases = [(collect(1.0:45.0), 1), (collect(1.0:45.0), 4), (collect(1.0:45.0), 31), (SERIES, 2)]
            for (c, r) in zip(cases, ReactiveKernels.js_run(source, :picked, cases))
                expected = try
                    native(c...)
                catch e
                    e
                end
                if expected isa Exception
                    @test r.julia_error && r.error == string(nameof(typeof(expected)))
                else
                    @test r.error === nothing && agree(expected, r.value)
                end
            end
        end
        bodies = [replace(source, r"(?m)^const _rk_bound_.*\n" => "") for source in sources]
        @test all(==(first(bodies)), bodies)
        @test occursin("_rk_bound_window.start", first(bodies))
    end

    @testset "an error that is given a name is thrown" begin
        source = ReactiveKernels.js_source(js_fn_named_throw; have = (:x, :k), want = :r, types = (; x = V, k = Int), name = :f)
        if NODE
            good, bad = ReactiveKernels.js_run(source, :f, [([2.0, 5.0], 0), ([2.0, 5.0], 1)])
            @test good.value == 10.0
            @test bad.julia_error && bad.error == "DomainError"
        end
    end

    @testset "zeros and ones of whole numbers and of Bool" begin
        source = ReactiveKernels.js_source(js_fn_counts; have = (:x, :k), want = :r, types = (; x = V, k = Int), name = :f)
        if NODE
            cases = [([0.5, 2.0, 3.0], 2), ([0.5], 1), (Float64[], 3), (Float64[], 0)]
            for (case, got) in zip(cases, ReactiveKernels.js_run(source, :f, cases))
                counts, large, places, all_small = js_fn_fill_counts(case...)
                @test Tuple(map(collect, got.value)) == (counts, large, places, all_small)
                @test all(b -> b isa Bool, got.value[2]) && all(b -> b isa Bool, got.value[4])
            end
        end
    end

    @testset "a tuple in one arm and an error in the other: $name" for (name, k) in (
            ("taken apart", js_fn_pair_or_throw), ("by index", js_fn_both_or_throw), ("the error first", js_fn_throw_or_both))
        source = ReactiveKernels.js_source(k; have = (:x, :k), want = :r, types = (; x = V, k = Int), name = :f)
        native = ReactiveKernels.prepare(k; have = (:x, :k), want = :r)
        @test_throws ArgumentError native([2.0, 5.0], 1)
        if NODE
            good, bad = ReactiveKernels.js_run(source, :f, [([2.0, 5.0], 0), ([2.0, 5.0], 1)])
            @test good.value == native([2.0, 5.0], 0) == -3.0
            @test bad.julia_error && bad.error == "ArgumentError"
        end
    end

    # A JavaScript function is written for each of a helper's argument types.
    # The values of the running program end this recursion, not its types.
    @testset "a helper that calls itself with ever larger types is refused" begin
        for kernel in (js_fn_nest, js_fn_nest_view)
            e = try
                ReactiveKernels.js_source(kernel)
            catch err
                err
            end
            @test e isa ReactiveKernels.JSEmissionError
            @test occursin("`js_nest` calls itself with argument types that grow at every call", e.message)
            # The place is the kernel's call, not a hundred calls inside it.
            @test count("called from", e.message) <= 1 && length(e.message) < 2000
        end
    end

    @testset "other helpers that call themselves are translated" begin
        x = 1.5
        for kernel in (js_fn_countdown, js_fn_apart, js_fn_positions)
            source = ReactiveKernels.js_source(kernel; name = :total)
            NODE || continue
            r = only(ReactiveKernels.js_run(source, :total, [(x,)]))
            @test r.error === nothing && r.value == prepare(kernel)(x)
        end
    end

    @testset "a call whose value is known keeps its error: $name" for (name, kernel) in (
            (:returned, js_fn_returned), (:marked, js_fn_marked),
            (:in_a_local, js_fn_in_a_local), (:of_a_tuple, js_fn_of_a_tuple))
        source = ReactiveKernels.js_source(kernel; name = :f)
        NODE || continue
        right, short, turned = ReactiveKernels.js_run(source, :f, [([1.0, 2.0], 2), ([1.0, 2.0], 3), ([2.0, 1.0], 2)])
        native(args...) = try prepare(kernel)(args...) catch e; nameof(typeof(e)) end
        for (r, expected) in ((right, native([1.0, 2.0], 2)), (short, native([1.0, 2.0], 3)), (turned, native([2.0, 1.0], 2)))
            @test expected isa Symbol ? occursin(string(expected), string(r.error)) : r.error === nothing && r.value == expected
        end
    end

    @testset "such a call without a translation is refused, not left out" begin
        e = try ReactiveKernels.js_source(js_fn_named; name = :f) catch err; err end
        @test e isa ReactiveKernels.JSEmissionError && occursin("`invoke`", e.message)
    end

    @testset "a predicate that is not a Bool is named" begin
        e = try
            ReactiveKernels.js_source(js_fn_truthy; have = (:x,), want = :k, types = (; x = V))
        catch err
            err
        end
        @test e isa ReactiveKernels.JSEmissionError && occursin("must return a `Bool`", e.message)
    end
end

end
