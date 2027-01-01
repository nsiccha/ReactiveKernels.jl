# Tuples and named tuples: their parts against Enzyme, against a central difference,
# and against the same kernel written without a tuple.

module Tuples
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using DifferentiationInterface: AutoEnzyme
using MutatingFunctions
import Enzyme, ReactiveKernelsJS
isdefined(@__MODULE__, :difference) || include("differences.jl")

module Kernels
using ReactiveKernels
const V, I = Vector{Float64}, Vector{Int}

# As most models write it: a named tuple of the parameters, read by name.
@kernel parameters_by_name(q::V, y::V) = begin
    alpha = q[1]
    sigma = exp(q[2])
    parameters = (; alpha, scale = sigma, both = [alpha, sigma])
    mu = parameters.alpha + parameters.both[2]
    lp::Float64 = -sum(abs2, (y .- mu) ./ parameters.scale) / 2 - length(y) * log(parameters.scale)
end
# An array of numbers, read whole and by entries.
@kernel in_an_array(q::V, y::V) = begin
    x = [q[1], 2, q[2] * q[1]]
    lp::Float64 = sum(x .^ 2) + x[3] * x[1] + sum(y)
end
@kernel inside_a_statement(q::V, y::V) = begin
    lp::Float64 = begin
        p = (a = q[1], b = q[2] .* y, inner = (; c = q[1] * q[2], n = length(y)))
        (; b, a) = p
        first_one, second = p.a^2, p[2]
        first_one, second = second, first_one
        third = p[:inner]
        sum(first_one .* b) + second * a + third.c * third.n + p.inner[1] + sum((a, 2a, second))
    end
end
@kernel chosen_tuple(q::V, k::Int) = begin
    lp::Float64 = begin
        p = k > 0 ? (; a = q[1], b = q[2]^2) : (; a = q[2], b = 1.0)
        if k > 1
            p = (; p.a, b = p.b * q[1])
        end
        p.a * p.b
    end
end
# `n` and `flag` carry no gradient.
@kernel carried(q::V, y::V) = begin
    lp::Float64 = begin
        state = (; level = q[1], trend = q[2], seen = (n = 0, flag = false))
        for t in eachindex(y)
            (; level, trend) = state
            next = level + trend * y[t]
            state = (; level = tanh(next), trend = trend * 0.9 + next * q[1], seen = (n = state.seen.n + 1, flag = y[t] > 0))
        end
        state.level * state.seen.n + (state.seen.flag ? state.trend^2 : 0.0)
    end
end
@kernel swapped(q::V, y::V) = begin
    lp::Float64 = begin
        a, b = q[1], q[2]
        for t in eachindex(y)
            a, b = b * y[t], a + b
        end
        a * b
    end
end
@kernel given_by_a_loop(q::V, y::V) = begin
    sums = begin
        a, b = 0.0, 1.0
        for t in eachindex(y)
            a += y[t] * q[1]
            b += q[2]^2 * y[t]^2
        end
        (; total = a, squares = b, scaled = y .* q[1])
    end
    lp::Float64 = sums.total / sums.squares + sum(abs2, sums.scaled)
end
@kernel scan_of_a_tuple(q::V, y::V) = begin
    x = scan(y, Ref(q); init = (0.0, 1.0)) do carry, yt, q
        level = 0.5 * carry[1] + yt * q[1]
        spread = carry[2] * q[2] + level^2
        ((level, spread), level * spread)
    end
    lp::Float64 = sum(sin.(x))
end
@kernel moments(x::V) = begin
    total::Float64 = sum(x)
    squares::Float64 = sum(abs2, x)
end
@kernel results_of_a_kernel(q::V, y::V) = begin
    m = moments(q .* y)
    lp::Float64 = m.total * m.squares
end
# What no gradient flows through may be handed on whole.
total_of(p) = p.a + sum(p.b)
@kernel handed_on(q::V, y::V) = begin
    data = (; a = 2.0, b = y .* 2)
    c::Float64 = total_of(data)
    lp::Float64 = q[1] * c + q[2] * data.a
end
# A function whose steps are read gets the parts.
@kernel handed_on_active(q::V, y::V) = begin
    p = (; a = q[1] * q[2], b = q[2] .* y)
    lp::Float64 = total_of(p) * q[1]
end
@kernel wrapped_active(q::V, y::V) = begin
    p = Some((; a = q[1], b = y))
    lp::Float64 = total_of(p.value)
end
# Two arms whose tuples differ, or have one type but not both their parts here.
@kernel other_names(q::V, k::Int) = begin
    lp::Float64 = begin
        p = k > 0 ? (; a = q[1], b = q[2]) : (; b = q[1], a = q[2])
        p.a
    end
end
@kernel other_length(q::V, k::Int) = begin
    lp::Float64 = begin
        p = (q[1], q[2])
        k > 0 && (p = (q[1],))
        p[1]
    end
end
@kernel from_the_data(q::V, data::@NamedTuple{a::Float64, b::Float64}, k::Int) = begin
    lp::Float64 = begin
        p = k > 0 ? data : (; a = 1.0, b = 2.0)
        p.a * q[1]
    end
end
@kernel or_throws(q::V, k::Int) = begin
    lp::Float64 = begin
        p = k >= 0 ? (; a = q[1], b = q[2]) : throw(DomainError(k))
        p.a * p.b
    end
end
@kernel or_from_a_call(q::V, y::V, k::Int) = begin
    lp::Float64 = begin
        p = k > 0 ? (q[1], q[2]) : extrema(y)
        p[1] * p[2]
    end
end
@kernel or_from_a_call_inside(q::V, y::V, k::Int) = begin
    lp::Float64 = begin
        p = k > 0 ? (; a = q[1], b = (q[1], q[2])) : (; a = q[2], b = extrema(y))
        p.a * p.b[2]
    end
end
# A dot runs over the parts of a tuple. The call without it gives something else.
@kernel first_of_each(q::V) = begin
    lp::Float64 = begin
        pairs = ((q[1], 1.0), (q[2], 2.0))
        a = first.(pairs)
        a[1] * a[2]
    end
end
@kernel sum_of_each(q::V) = begin
    lp::Float64 = begin
        p = (q[1], q[2])
        last(sum.(p)) * q[1]
    end
end
@kernel compared_each(q::V, lo::NTuple{2,Float64}, hi::NTuple{2,Float64}) = begin
    lp::Float64 = begin
        below = lo .< hi
        q[1] * (below == (true, true) ? 1.0 : 2.0)
    end
end
@kernel all_of_it(q::V, y::V) = begin
    lp::Float64 = begin
        p = (2.0, 3.0)
        z = y[1:2] .* p
        q[1] * z[1] + q[2] * z[2]
    end
end
# One statement with a loop that sets several names, from what has more parts or fewer.
@kernel nested_from_a_loop(q::V, y::V) = begin
    (a, b) = begin
        s, r = 0.0, 1.0
        for t in eachindex(y)
            s += y[t] * q[1]
            r += q[2]^2 * y[t]^2
        end
        ((s, r), s * q[2])
    end
    lp::Float64 = a[1] / a[2] + b^2
end
@kernel more_than_names(q::V, y::V) = begin
    (a, b) = begin
        s = 0.0
        for t in eachindex(y)
            s += y[t] * q[1]
        end
        (s, s * q[2], 3.0)
    end
    lp::Float64 = a + b^2
end
@kernel an_array_to_names(q::V, y::V) = begin
    (a, b) = begin
        x = zeros(2)
        for t in 1:2
            x[t] = y[t] * q[t]
        end
        x
    end
    lp::Float64 = a * b^2
end
# A line that is one call of a function, which the core calls as it is. What nobody reads of its tuple is no reason to take the whole tuple for the rest.
doubled_and_one(q) = (q .* 2.0, 1.0)
low_and_high(q, y) = (q[1] * sum(y), 2.0 * q[2], q[1]^2)
doubled(q) = 2.0 .* q
@kernel nobody_reads_the_second(q::V, y::V) = begin
    (a, b) = doubled_and_one(q)
    lp::Float64 = sum(q) * length(a) + q[1] * last(a) + sum(y)
end
@kernel nobody_reads_the_first(q::V, y::V) = begin
    (a, b, c) = low_and_high(q, y)
    lp::Float64 = b * q[1] + c
end
@kernel all_are_read(q::V, y::V) = begin
    (a::Float64, b::Float64) = low_and_high(q, y)
    lp::Float64 = a * b
end
@kernel an_array_of_a_function(q::V, y::V) = begin
    (a, b) = doubled(q)
    lp::Float64 = q[1] * length(a) + sum(y)
end
# Tuples in the cells of a plate, and beside it.
@kernel in_a_cell(q::V, y::V) = begin
    p = (; mu = q[1], scale = exp(q[2]))
    cells = plate(y) do yi
        r = (; low = yi - p.mu, high = yi + p.mu)
        s = (p.scale * p.mu, 2.0)
        r.low * r.high / s[1] + s[2]
    end
    lp::Float64 = sum(cells) + p.scale
end
total_with(p, x) = p.a * x + p.b
@kernel whole_in_a_plate_of_data(q::V, y::V) = begin
    p = (; a = 2.0, b = length(y) + 0.5)
    known = plate(y) do yi
        total_with(p, yi)
    end
    lp::Float64 = sum(known) * q[1] + sum(known .* q[2])
end
# A plate over a tuple has a cell for each entry. As RKPPL writes the priors of several
# parameters, beside vectors of constants.
@kernel over_a_tuple(q::V, y::V) = begin
    ab = (q[1], exp(q[2]))
    location, scale = [0.5, -1.0], [10.0, 2.0]
    cells = plate(ab, location, scale) do v, l, d
        -((v - l) / d)^2 / 2 - log(d)
    end
    lp::Float64 = sum(cells) + sum(ab[1] .* y)
end
# The same with the type of the constants in the text, as RKPPL has it. The core makes such an
# array anew in every call, with `prepare_nonallocating` too, so this one stands apart below.
@kernel beside_typed_constants(q::V, y::V) = begin
    ab = (q[1], exp(q[2]))
    location, scale = Float64[0.5, -1.0], Float64[10.0, 2.0]
    cells = plate(ab, location, scale) do v, l, d
        -((v - l) / d)^2 / 2 - log(d)
    end
    lp::Float64 = sum(cells) + sum(ab[1] .* y)
end
@kernel over_a_tuple_alone(q::V, y::V) = begin
    cells = plate((q[1], q[2] * q[1], 2.0, q[1])) do v
        v^3 / 2
    end
    lp::Float64 = sum(cells) * cells[2] + sum(y)
end
# A tuple of data: written here, and one that the call is given.
@kernel tuple_of_constants(q::V, y::V) = begin
    m = (0.5, 1.5)
    cells = plate(q, m) do v, l
        -(v - l)^2 / 2
    end
    lp::Float64 = sum(cells) + sum(y) * q[1]
end
@kernel tuple_from_the_call(q::V, t::NTuple{2,Float64}) = begin
    cells = plate(q, t) do v, l
        exp(v) * l
    end
    lp::Float64 = sum(cells)
end
# Each cell decides for itself, so the cells are the passes of a loop.
@kernel tuple_with_a_branch(q::V, y::V) = begin
    cells = plate((q[1], -q[2], q[1] * q[2])) do v
        v > 0 ? log(v) * q[2] : v^2
    end
    lp::Float64 = sum(cells) + sum(y)
end
# A tuple of data in a cell, which every cell reads.
@kernel data_tuple_in_a_cell(q::V, y::V) = begin
    cells = plate(y) do yi
        inner = plate((0.5, 1.5)) do v
            v^2 * q[1] * yi + q[2]
        end
        sum(inner)
    end
    lp::Float64 = sum(cells)
end
# What a plate over a tuple does not take. In this one each cell would make an array that
# the gradient flows through.
@kernel tuple_in_a_cell(q::V, y::V) = begin
    cells = plate(y) do yi
        inner = plate((yi * q[1], q[2])) do v
            v^2 * q[1]
        end
        sum(inner)
    end
    lp::Float64 = sum(cells)
end
@kernel tuple_of_two_types(q::V, y::V) = begin
    cells = plate((q[1], 2)) do v
        v^2
    end
    lp::Float64 = sum(cells) + sum(y)
end
@kernel three_beside_two(q::V, t::NTuple{3,Float64}) = begin
    cells = plate(q, t) do v, l
        v * l
    end
    lp::Float64 = sum(cells)
end
# Beside data whose length the call decides. An axis of length one is not repeated, neither the
# tuple's nor that of the data.
@kernel tuple_beside_data(q::V, y::V) = begin
    cells = plate((q[1], exp(q[2])), y) do v, yi
        -(v - yi)^2 / 2
    end
    lp::Float64 = sum(cells)
end
@kernel one_beside_data(q::V, y::V) = begin
    cells = plate((q[1] * q[2],), y) do v, yi
        -(v - yi)^2 / 2
    end
    lp::Float64 = sum(cells)
end
@kernel tuple_of_singles(q::Vector{Float32}, k::Int32) = begin
    cells = plate((q[1], q[2]), (2.0f0, 0.5f0)) do v, l
        v^2 * l
    end
    lp::Float32 = sum(cells) * k
end
# A loop reads what a plate gives, and a plate what a loop gives.
@kernel plate_and_loop(q::V, y::V) = begin
    cells = plate(y) do yi
        exp(q[1]) * yi
    end
    x = begin
        x, level = zeros(length(y)), q[2]
        for t in eachindex(y)
            level = level * 0.5 + cells[t]
            x[t] = level
        end
        x
    end
    ends = plate(x, y) do xi, yi
        (xi - yi)^2 * q[2]
    end
    lp::Float64 = sum(ends)
end
@kernel loop_in_a_cell(q::V, y::V) = begin
    cells = plate(y) do yi
        s = begin
            s = 0.0
            for t in 1:3
                s += yi * q[1]
            end
            s
        end
        s
    end
    lp::Float64 = sum(cells)
end
@kernel shared_loop_in_a_cell(q::V, y::V) = begin
    cells = plate(y) do yi
        s = begin
            s = 0.0
            for t in 1:3
                s += q[1]
            end
            s
        end
        s * yi
    end
    lp::Float64 = sum(cells)
end
# What the loop reads waits for a cell itself.
@kernel waiting_loop_in_a_cell(q::V, y::V) = begin
    cells = plate(y) do yi
        a = 2 * q[1]
        s = begin
            s = 0.0
            for t in 1:3
                s += a
            end
            s
        end
        s * yi
    end
    lp::Float64 = sum(cells)
end
@kernel waiting_scan_in_a_cell(q::V, y::V) = begin
    cells = plate(y) do yi
        a = 2 .* q
        path = scan(a; init = 0.0) do carry, x
            c = carry + x
            (c, c)
        end
        sum(path) * yi
    end
    lp::Float64 = sum(cells)
end
@kernel no_such_part(q::V) = begin
    lp::Float64 = begin
        p = (; a = q[1])
        p.b
    end
end
@kernel changes_names(q::V) = begin
    lp::Float64 = begin
        p = (; a = q[1])
        for t in 1:3
            p = (; b = q[1])
        end
        q[1]
    end
end
@kernel of_singles(q::Vector{Float32}, k::Int32) = begin
    p = (; a = q[1], k, small = 0x02)
    lp::Float32 = p.a^2 * p.k + q[2] * p.small
end
end

const K = Kernels
central(f, x::Vector) = map(eachindex(x)) do i
    h = cbrt(eps()) * max(1, abs(x[i]))
    up, down = copy(x), copy(x)
    up[i] += h
    down[i] -= h
    (f(up) - f(down)) / (up[i] - down[i])
end
# Each call stays a call, and its result is kept. The core compiles a kernel into its caller,
# and Julia can leave out work there whose result nobody reads.
@noinline once(f::F, args::Vararg{Any,N}) where {F,N} = f(args...)
kept(f::F, args::Vararg{Any,N}) where {F,N} = (Base.donotdelete(once(f, args...)); nothing)
bytes(f::F, args::Vararg{Any,N}) where {F,N} = (kept(f, args...); @allocated kept(f, args...))
near(a, b, tol) = all(isapprox.(a, b; rtol = tol, atol = tol))
series(n) = [sin(0.7i) + cos(1.7i) / 2 for i in 1:n]
const Q = [0.4, 0.7]
@testset "tuples: the count of bytes sees an array" begin
    @test bytes(copy, Q) >= sizeof(Q)
    # Julia can leave a small result out if nobody keeps it.
    @test bytes(q -> Ref(q[1]), Q) > 0
end
const CASES = [
    (K.parameters_by_name, (series(5), Float64[], series(1))),
    (K.in_an_array, (series(2),)),
    (K.inside_a_statement, (series(2), series(2) .+ 1)),
    (K.chosen_tuple, (0, 1, 2)),
    (K.or_throws, (0, 1)),
    (K.carried, (series(5), Float64[], series(1))),
    (K.swapped, (series(5), Float64[], series(1))),
    (K.given_by_a_loop, (series(5), Float64[], series(1))),
    (K.scan_of_a_tuple, (series(5), Float64[], series(1))),
    (K.results_of_a_kernel, (series(2), -series(2))),
    (K.handed_on, (series(5), Float64[])),
    (K.handed_on_active, (series(5), Float64[], series(1))),
    (K.in_a_cell, (series(5), Float64[], series(1))),
    (K.whole_in_a_plate_of_data, (series(5), Float64[])),
    (K.over_a_tuple, (series(5), Float64[])),
    (K.over_a_tuple_alone, (series(2),)),
    (K.tuple_of_constants, (series(2),)),
    (K.tuple_from_the_call, ((0.5, -1.5),)),
    (K.tuple_with_a_branch, (series(2),)),
    (K.data_tuple_in_a_cell, (series(5), Float64[], series(1))),
    (K.tuple_beside_data, (series(2), -series(2))),
    (K.one_beside_data, (series(1),)),
    (K.plate_and_loop, (series(5), Float64[], series(1))),
    (K.all_of_it, (series(3),)),
    (K.nested_from_a_loop, (series(5), Float64[], series(1))),
    (K.more_than_names, (series(5), Float64[], series(1))),
    (K.nobody_reads_the_second, (series(5), Float64[])),
    (K.nobody_reads_the_first, (series(5), Float64[])),
    (K.all_are_read, (series(5), Float64[])),
]
named(kernel) = only(n for n in names(K; all = true) if isdefined(K, n) && getfield(K, n) === kernel)

@testset "tuples: $(named(kernel))" for (kernel, others) in CASES
    g = gradient_kernel(kernel; active = :q, want = :lp)
    ours, density = prepare(g), prepare(kernel; want = :lp)
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    for other in others
        value, slope = ours(Q, other)
        @test near(value, density(Q, other), 1e-13)
        like_enzyme((slope,), (last(enzyme(Q, other)),), (central(q -> density(q, other), Q),); tolerance = 1e-12, known = 1e-7)
        reused = prepare_nonallocating(g, Q, other)
        @test near(last(reused(Q, other)), slope, 1e-12)
        @test bytes(reused, Q, other) == 0
    end
end

# What Julia gives for a tuple is not always what its parts suggest.
module AsJuliaHasThem
using ReactiveKernels
const V = Vector{Float64}
is_pair(x) = x isa Pair ? 1.0 : 2.0
is_named(x) = x isa NamedTuple ? 1.0 : 2.0
with_rest(x; d = 1.0, rest...) = x * d * is_named(rest)
with_none(x; d = 1.0, rest...) = isempty(rest) ? x * d : -x
# The colours of a pixel: `sum` adds them as `Int`, and `+` would not.
for T in (UInt8, Int8, Int16, Int32, Bool)
    @eval @kernel $(Symbol(:sum_of_, T))(q::V, k::Vector{$T}) = begin
        lp::Float64 = sum((k[1], k[2], k[3])) * q[1] + sum((k[1],)) * q[2]
    end
    @eval @kernel $(Symbol(:then_, T))(q::V, k::Vector{$T}) = begin
        lp::Float64 = sum((k[1], k[2], q[1])) * q[2]
    end
end
# The first part has a value for each cell.
@kernel sum_in_a_cell(q::V, k::Vector{UInt8}) = begin
    cells = plate(k) do x
        sum((x, x)) * q[1] + sum((x, 0x64, q[2]))
    end
    lp::Float64 = sum(cells)
end
for (name, c) in ((:first_two, :(sum(first((q[1], q[2], q[1]), 2)))), (:last_two, :(sum(last((q[1], q[2], q[1]), 2)))),
        (:first_two_of_data, :(sum(first((y[1], y[2], 5.0), 2)) * q[1])), (:last_two_of_data, :(sum(last((5.0, y[1], y[2]), 2)) * q[1])),
        (:first_of_pairs, :(is_pair(first(pairs((; a = q[1], b = y[1])))) * q[1])), (:last_of_pairs, :(is_pair(last(pairs((; a = q[1], b = y[1])))) * q[1])),
        (:type_of_pairs, :(is_named(pairs((; a = q[1]))) * q[1])), (:values_of_pairs, :(is_named(values(pairs((; a = q[1])))) * q[1])),
        (:first_of_data_pairs, :(is_pair(first(pairs((; a = y[1], b = 2.0)))) * q[1])), (:type_of_no_pairs, :(is_named(pairs((;))) * q[1])),
        (:rest_of_keywords, :(with_rest(q[1]; d = q[2]))), (:rest_with_one, :(with_rest(q[1]; d = q[2], e = 3.0))), (:no_rest, :(with_none(q[1]; d = q[2]))))
    @eval @kernel $name(q::V, y::V) = begin; lp::Float64 = $c; end
end
end
@testset "tuples: as Julia has them: $name" for (name, other, true_value, true_slope) in (
        # `Q` is `[0.4, 0.7]`, and the values are Julia's by hand.
        (:sum_of_UInt8, UInt8[200, 100, 50], 350 * 0.4 + 200 * 0.7, [350.0, 200.0]), (:sum_of_Int8, Int8[100, 100, 0], 200 * 0.4 + 100 * 0.7, [200.0, 100.0]),
        (:sum_of_Int16, Int16[30000, 30000, 1], 60001 * 0.4 + 30000 * 0.7, [60001.0, 30000.0]), (:sum_of_Bool, [true, true, false], 2 * 0.4 + 0.7, [2.0, 1.0]),
        (:sum_of_Int32, Int32[typemax(Int32), 1, 0], 2147483648 * 0.4 + 2147483647 * 0.7, [2147483648.0, 2147483647.0]),
        (:then_UInt8, UInt8[200, 100], 300.4 * 0.7, [0.7, 300.4]), (:then_Int8, Int8[100, 100], 200.4 * 0.7, [0.7, 200.4]),
        (:then_Int32, Int32[typemax(Int32), 1], 2147483648.4 * 0.7, [0.7, 2147483648.4]),
        (:sum_in_a_cell, UInt8[200, 100], 600 * 0.4 + 500 + 2 * 0.7, [600.0, 2.0]),
        (:first_two_of_data, [0.5, 0.1], 0.6 * 0.4, [0.6, 0.0]), (:last_two_of_data, [0.5, 0.1], 0.6 * 0.4, [0.6, 0.0]),
        (:first_of_data_pairs, [0.5, 0.1], 0.4, [1.0, 0.0]), (:type_of_no_pairs, [0.5], 0.8, [2.0, 0.0]),
        (:rest_of_keywords, [0.5], 0.4 * 0.7 * 2, [1.4, 0.8]), (:rest_with_one, [0.5], 0.4 * 0.7 * 2, [1.4, 0.8]), (:no_rest, [0.5], 0.4 * 0.7, [0.7, 0.4]))
    kernel = getglobal(AsJuliaHasThem, name)
    value, slope = prepare(gradient_kernel(kernel; active = :q, want = :lp))(Q, other)
    @test near(kernel(Q, other), true_value, 1e-13) && near(value, true_value, 1e-13)
    theirs = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    like_enzyme((slope,), (last(theirs(Q, other)),), (true_slope,); tolerance = 1e-12)
end
@testset "tuples: whole where Julia needs them: $name" for name in (:first_two, :last_two, :first_of_pairs, :last_of_pairs, :type_of_pairs, :values_of_pairs)
    # Each was a wrong value without an error.
    @test_throws "a tuple that the gradient flows through is handed on whole" gradient_kernel(getglobal(AsJuliaHasThem, name); active = :q, want = :lp)
end

# A line that is one call, `(a, b) = f(q)`, with one of its names read or both. These readers take a whole tuple as well, so a gradient that
# reads the tuple for its first part gives another number without an error.
module LinesOfTwoNames
using ReactiveKernels
const V = Vector{Float64}
array_first(q) = (2.0 .* q, 1.5)
number_first(q) = (q[1] * q[2], 2.0 * q[2])
centred(w) = (w .- sum(w) / length(w), sum(w) / length(w))
const LINES = (:((a, b) = array_first(q)), :((a, b) = number_first(q)), :((a, b) = centred(w)), :((a, b) = Pair(c, d)))
const READERS = (:(sum(q) * length(a)), :(q[2] * first(a)), :(q[2] * last(a)), :((s = 0.0; for i in eachindex(a); s += q[1] * i; end; s)), :(sum(a) * q[2]))
const NAMES = Tuple{String,Symbol}[]
for (i, line) in enumerate(LINES), (j, reader) in enumerate(READERS), (other, lp) in (("the other name is not read", reader), ("both are read", :($reader + b * q[1])))
    # A `sum` of one number has no gradient in any kernel.
    j == length(READERS) && i in (2, 4) && continue
    name = Symbol(:line_, i, :_reader_, j, lp === reader ? :_alone : :_with_b)
    @eval @kernel $name(q::V, w::V) = begin
        c = q[1] * 1.0
        d = q[2] * 3.0
        $line
        lp::Float64 = $lp
    end
    push!(NAMES, ("$line, $(Base.remove_linenums!(reader)), $other", name))
end
@kernel sum_of_the_first(q::V) = begin
    (a, b) = number_first(q)
    lp::Float64 = sum(a) * q[2]
end
@kernel largest(q::V, w::V) = begin
    (m, i) = findmax(w)
    lp::Float64 = m * q[1]^2 + i * q[2]
end
push!(NAMES, ("(m, i) = findmax(w), both are read", :largest))
end
@testset "tuples: a line with two names: $what" for (what, name) in LinesOfTwoNames.NAMES
    kernel, q, w = getglobal(LinesOfTwoNames, name), [3.0, 1.0], [4.0, 1.0, 2.0, 7.0]
    density = prepare(extract(kernel; want = :lp))
    value, slope = prepare(gradient_kernel(kernel; active = :q, want = :lp))(q, w)
    @test value ≈ density(q, w) rtol = 1e-13
    @test slope ≈ central(x -> density(x, w), q) rtol = 1e-7 atol = 1e-9
end
@testset "tuples: a plate over one, beside typed constants" begin
    typed, plain = (prepare(gradient_kernel(k; active = :q, want = :lp)) for k in (K.beside_typed_constants, K.over_a_tuple))
    for y in (series(5), Float64[])
        @test typed(Q, y) == plain(Q, y)
    end
end
@testset "tuples: other number types and JavaScript" begin
    value, slope = prepare(gradient_kernel(K.of_singles; active = :q))(Float32[3, 5], Int32(4))
    @test (value, slope) === (46.0f0, slope) && slope == Float32[24, 2] && slope isa Vector{Float32}
    value, slope = prepare(gradient_kernel(K.tuple_of_singles; active = :q))(Float32[3, 5], Int32(4))
    @test (value, slope) === (122.0f0, slope) && slope == Float32[48, 20] && slope isa Vector{Float32}
    if ReactiveKernelsJS.default_node() !== nothing
        for (kernel, other) in ((K.over_a_tuple, series(3)), (K.parameters_by_name, series(3)), (K.chosen_tuple, 2), (K.inside_a_statement, series(2)))
            g = gradient_kernel(kernel; active = :q, want = :lp)
            value, slope = only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(Q, other)])).value
            @test near(value, prepare(g)(Q, other)[1], 1e-13) && near(slope, prepare(g)(Q, other)[2], 1e-13)
        end
    end
end

@testset "tuples: refused by name" begin
    @test_throws "a tuple that the gradient flows through is handed on whole" gradient_kernel(K.wrapped_active; active = :q, want = :lp)
    @test_throws "a branch gives" gradient_kernel(K.other_names; active = :q, want = :lp)
    @test_throws "after one arm of a branch" gradient_kernel(K.other_length; active = :q, want = :lp)
    @test_throws "one that was made elsewhere" gradient_kernel(K.from_the_data; active = :q, want = :lp)
    @test_throws "one that was made elsewhere" gradient_kernel(K.or_from_a_call; active = :q, want = :lp)
    @test_throws "one that was made elsewhere" gradient_kernel(K.or_from_a_call_inside; active = :q, want = :lp)
    for kernel in (K.first_of_each, K.sum_of_each, K.compared_each)
        @test_throws "runs over the parts of a tuple" gradient_kernel(kernel; active = :q, want = :lp)
    end
    @test_throws "where a loop makes the array anew in every pass" gradient_kernel(K.tuple_in_a_cell; active = :q, want = :lp)
    @test_throws "a plate over a Tuple{Float64, Int64}" gradient_kernel(K.tuple_of_two_types; active = :q, want = :lp)
    @test_throws DimensionMismatch prepare(gradient_kernel(K.three_beside_two; active = :q, want = :lp))(Q, (1.0, 2.0, 3.0))
    beside_data = prepare(gradient_kernel(K.tuple_beside_data; active = :q, want = :lp))
    for n in (0, 1, 3)
        @test_throws DimensionMismatch beside_data(Q, series(n))
    end
    @test_throws DimensionMismatch prepare(gradient_kernel(K.one_beside_data; active = :q, want = :lp))(Q, series(3))
    @test_throws "one expression with several results" gradient_kernel(K.an_array_to_names; active = :q, want = :lp)
    @test_throws "one expression with several results" gradient_kernel(K.an_array_of_a_function; active = :q, want = :lp)
    @test_throws ReactiveKernelsDerivatives.GradientError gradient_kernel(LinesOfTwoNames.sum_of_the_first; active = :q, want = :lp)
    for kernel in (K.loop_in_a_cell, K.shared_loop_in_a_cell, K.waiting_loop_in_a_cell,
            K.waiting_scan_in_a_cell)
        @test_throws "a loop in the cell of a plate" gradient_kernel(kernel; active = :q, want = :lp)
    end
    @test_throws DomainError prepare(gradient_kernel(K.or_throws; active = :q, want = :lp))(Q, -1)
    @test_throws "part `b` of a tuple without it" gradient_kernel(K.no_such_part; active = :q, want = :lp)
    @test_throws "a loop in which `p` is a" gradient_kernel(K.changes_names; active = :q, want = :lp)
end

# A value that the result does not use may be left out, and with it its error: the docstring of `gradient_kernel` says so.
module Unread
using ReactiveKernels
const V = Vector{Float64}
square_of_the_first(a, b) = a^2
@kernel by_place(q::V) = begin
    p = (q[1], log(q[2]))
    lp::Float64 = p[1]^2
end
@kernel by_name(q::V) = begin
    p = (; a = q[1], b = log(q[2]))
    lp::Float64 = p.a^2
end
@kernel of_a_pair(q::V) = begin
    p = q[1] => log(q[2])
    lp::Float64 = p.first^2
end
@kernel an_argument(q::V) = begin
    lp::Float64 = square_of_the_first(q[1], log(q[2]))
end
@kernel a_line(q::V) = begin
    lp::Float64 = begin
        t = log(q[2])
        q[1]^2
    end
end
end

@testset "tuples: what the result does not use: $name" for name in (:by_place, :by_name, :of_a_pair, :an_argument, :a_line)
    kernel = getglobal(Unread, name)
    g, density = gradient_kernel(kernel; active = :q, want = :lp), prepare(kernel; want = :lp)
    enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
    defined, undefined = [0.5, 2.0], [0.5, -1.0]
    @test density(defined) == 0.25
    @test last(enzyme(defined)) == [1.0, 0.0]
    @test_throws DomainError density(undefined)
    @test_throws DomainError enzyme(undefined)
    for q in (defined, undefined)
        @test prepare(g)(q) == (0.25, [1.0, 0.0])
        @test prepare(g; want = :q_bar)(q) == [1.0, 0.0]
    end
end
end
