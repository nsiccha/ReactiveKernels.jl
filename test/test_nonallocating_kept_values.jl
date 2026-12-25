# What `prepare_nonallocating` keeps beyond one array per step: the prepared
# gradient of an `ad_value_and_gradient_kernel` a program calls, the program of a
# kernel a loop calls, and the records a comprehension collects.
using ReactiveKernels, DifferentiationInterface, MutatingFunctions, Test
using LinearAlgebra: axpy!, mul!
import Enzyme

@kernel kv_spring(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy = s * sum(abs2, a .- b) / 2
end
const kv_slope = ad_value_and_gradient_kernel(kv_spring, AutoEnzyme(); active = :a, want = :energy)
const kv_slopes = ad_value_and_gradient_kernel(kv_spring, AutoEnzyme(); active = (:a, :s), want = :energy)
@kernel kv_term(point::Vector{Float64}, anchor::Vector{Float64}, s::Float64) = begin
    value, slope = kv_slopes(point, anchor, s)
end
@kernel kv_line(q::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    value, slope = kv_slope(q, b, s)
    both, slopes = kv_slopes(q, b, s)
    total = value + both + slopes.s
    moved = slope .+ slopes.a
end
# A comprehension of records over two axes, read by two more.
@kernel kv_terms(points::Array{Float64,3}, anchors::Matrix{Float64}, s::Float64) = begin
    terms = [kv_term(points[:, j, k], anchors[:, k], s) for j in axes(points, 2), k in axes(points, 3)]
    values = [t.value for t in terms]
    slopes = stack(t.slope.a for t in terms)
end
# The same per station, in a loop around a kernel that holds a comprehension.
@kernel kv_station(points::Matrix{Float64}, anchor::Vector{Float64}, s::Float64) = begin
    terms = [kv_term(points[:, j], anchor, s) for j in axes(points, 2)]
    values = [t.value for t in terms]
    slopes = stack([t.slope.a for t in terms])
end
@kernel kv_stations(points::Array{Float64,3}, anchors::Matrix{Float64}, s::Float64) = begin
    out = begin
        values = zeros(size(points, 2), size(points, 3))
        slopes = zeros(size(points))
        for k in axes(points, 3)
            r = kv_station(points[:, :, k], anchors[:, k], s)
            values[:, k] = r.values
            slopes[:, :, k] = r.slopes
        end
        (values, slopes)
    end
end
# Trials per slot, with a `break`.
@kernel kv_settle(points::Matrix{Float64}, anchors::Matrix{Float64}, s::Float64, rate::Float64) = begin
    settled = begin
        settled = copy(points)
        for k in axes(points, 2)
            x = points[:, k]
            trial = 0
            while trial < 4
                value, slope = kv_slope(x, anchors[:, k], s)
                value < 1e-3 && break
                x = x .- rate .* slope
                trial += 1
            end
            settled[:, k] = x
        end
        settled
    end
end

kv_steps(kernel, S) = count(zip(getfield(kernel, :callables), getfield(kernel, :caches))) do (op, slot)
    op isa S && slot !== nothing
end
kv_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))
kv_flat(x) = x isa Union{Tuple,NamedTuple,AbstractArray{<:Union{AbstractArray,Tuple,NamedTuple}}} ?
    reduce(vcat, map(kv_flat, x isa AbstractArray ? vec(x) : collect(Any, values(x))); init = Float64[]) :
    vec(collect(Float64, x isa Number ? [x] : x))

const KV_POINTS = [sin(i + 2j + 3k) for i in 1:2, j in 1:3, k in 1:4]
const KV_ANCHORS = [cos(i * k) for i in 1:2, k in 1:4]

@testset "a derivative kernel in a program keeps its storage" begin
    RK = ReactiveKernels
    near = KV_POINTS[:, 1, :]; near[:, 2] = KV_ANCHORS[:, 2]
    cases = ((kv_line, (:total, :moved), (KV_POINTS[:, 1, 1], KV_ANCHORS[:, 1], 2.0)),
             (kv_terms, (:values, :slopes), (KV_POINTS, KV_ANCHORS, 2.0)),
             (kv_stations, :out, (KV_POINTS, KV_ANCHORS, 2.0)),
             (kv_settle, :settled, (near, KV_ANCHORS, 2.0, 0.1)))
    for (k, want, args) in cases
        plain, kept = prepare(k; want), prepare_nonallocating(k; want)
        given = deepcopy(args)
        expected, got = plain(args...), kept(args...)
        @test typeof(got) === typeof(expected)
        @test kv_flat(got) ≈ kv_flat(expected) rtol = 1e-14
        @test kv_bytes(kept, args...) == 0
        # The second call and every later one, at other values.
        other = map(x -> x isa AbstractArray ? 2 .* x : x, args)
        @test kv_flat(kept(other...)) ≈ kv_flat(plain(other...)) rtol = 1e-14
        @test isequal(args, given)
    end
    line = prepare_nonallocating(kv_line; want = (:total, :moved))
    @test kv_steps(line, RK._KeptGradientStep) == 2

    # Other sizes, and back.
    plain = prepare(kv_line; want = (:total, :moved))
    for n in (2, 5, 1, 2)
        args = (sin.(1:n), cos.(1:n), 1.5)
        @test kv_flat(line(args...)) ≈ kv_flat(plain(args...))
        @test kv_flat(line(args...)) ≈ kv_flat(plain(args...))
    end
    terms = prepare_nonallocating(kv_terms; want = (:values, :slopes))
    plain = prepare(kv_terms; want = (:values, :slopes))
    for (n, m) in ((3, 4), (1, 2), (3, 4))
        args = (KV_POINTS[:, 1:n, 1:m], KV_ANCHORS[:, 1:m], 1.5)
        @test kv_flat(terms(args...)) ≈ kv_flat(plain(args...))
    end
end

# Each kernel reads something that an earlier call or an earlier pass wrote.
@kernel kv_step(q::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    value, slope = kv_slope(q, b, s)
    moved = slope .- q
end
@kernel kv_previous(points::Matrix{Float64}, b::Vector{Float64}) = begin
    out = begin
        out = zeros(size(points))
        before = zeros(size(points, 1))
        for k in axes(points, 2)
            value, slope = kv_slope(points[:, k], b, 2.0)
            out[:, k] = slope .- before
            before = slope
        end
        out
    end
end
# A kernel that returns what it was given, in another order.
@kernel kv_swap(a::Vector{Float64}, b::Vector{Float64}) = begin
    first = b
    second = a
    size = sum(a)
end
@kernel kv_turns(a::Vector{Float64}, b::Vector{Float64}) = begin
    out = begin
        pair = kv_swap(a, b)
        for i in 1:3
            pair = kv_swap(pair.first, pair.second)
        end
        (pair.first, pair.second, pair.size)
    end
end
@kernel kv_rows(x::Matrix{Float64}) = begin
    rows = [(; row = x[:, k], total = sum(x[:, k])) for k in axes(x, 2)]
end
@kernel kv_rows_again(rows::Vector{@NamedTuple{row::Vector{Float64}, total::Float64}}, x::Matrix{Float64}) = begin
    out = begin
        rows2 = [(; row = 2 .* x[:, k], total = sum(x[:, k])) for k in axes(x, 2)]
        before = stack(r.row for r in rows)
        for k in axes(x, 2)
            before[1, k] -= rows2[k].total
        end
        (rows2, before)
    end
end
# A list of one array, which the loop goes on to change.
@kernel kv_changed(x::Vector{Float64}) = begin
    out = begin
        a = copy(x)
        rows = [a for i in 1:2]
        a[1] = 7.0
        b = zeros(2)
        for i in 1:2
            b[i] = rows[i][1]
        end
        b
    end
end
# The same through a call that writes: Julia's list holds one array twice.
@kernel kv_refilled(x::Vector{Float64}) = begin
    out = begin
        y = 2 .* x
        stack([begin
            fill!(y, j)
            y
        end for j in 1:2])
    end
end
kv_refill(y, j) = (y .= j; nothing)
kv_add(x, y) = (axpy!(1.0, x, y); nothing)
@kernel kv_refilled_by(x::Vector{Float64}) = begin
    out = begin
        y = 2 .* x
        stack([begin
            kv_refill(y, j)
            y
        end for j in 1:2])
    end
end
# The array is an input, which a call changes that is not known to, or one that
# writes its last argument.
@kernel kv_input_refilled(y::Vector{Float64}) = begin
    out = stack([begin
        kv_refill(y, j)
        y
    end for j in 1:2])
end
@kernel kv_input_added(x::Vector{Float64}, y::Vector{Float64}) = begin
    out = stack([begin
        kv_add(x, y)
        y
    end for j in 1:2])
end
# An array of the entry's own, written by such a call, which reads the inputs.
@kernel kv_multiplied(A::Matrix{Float64}, xs::Vector{Vector{Float64}}) = begin
    out = stack([begin
        y = zeros(size(A, 1))
        mul!(y, A, xs[j])
        y
    end for j in eachindex(xs)])
end
@kernel kv_filled(x::Matrix{Float64}) = begin
    lists = [begin
        a = zeros(size(x, 1))
        for i in axes(x, 1)
            a[i] = i * x[i, k]
        end
        a
    end for k in axes(x, 2)]
    out = stack(lists)
end

# Entries that index from the end, whole rows of a list and computed ones.
@kernel kv_reversed(rows::Vector{Vector{Float64}}) = begin
    whole = stack(rows[end + 1 - k] for k in eachindex(rows))
    moved = stack(2 .* rows[end + 1 - k] .- rows[begin][end] for k in eachindex(rows))
end

@testset "an entry indexes from the end" begin
    rows = [KV_POINTS[:, k, 1] for k in axes(KV_POINTS, 2)]
    want = (:whole, :moved)
    plain, kept = prepare(kv_reversed; want), prepare_nonallocating(kv_reversed; want)
    for scale in (1.0, -3.0), now in (rows, reverse(rows), rows[1:1], rows)
        given = scale .* now
        @test kv_flat(kept(given)) == kv_flat(plain(given))
        @test kv_bytes(kept, given) == 0
    end
end

@testset "a kept value is never read after it was overwritten" begin
    q, b = KV_POINTS[:, 1, 1], KV_ANCHORS[:, 1]
    # The derivative of the last call as an input of the next.
    plain, kept = prepare(kv_step; want = (:value, :slope, :moved)), prepare_nonallocating(kv_step; want = (:value, :slope, :moved))
    first_slope = copy(kept(q, b, 2.0)[2])
    again = kept(q, b, 2.0)[2]
    @test kv_flat(kept(again, b, 2.0)) ≈ kv_flat(plain(first_slope, b, 2.0))
    @test kv_flat(kept(q, copy(b), 2.0)) ≈ kv_flat(plain(q, b, 2.0))
    for (k, want, args) in ((kv_previous, :out, (KV_POINTS[:, :, 1], b)), (kv_turns, :out, (q, b)),
                            (kv_changed, :out, (q,)), (kv_refilled, :out, (q,)), (kv_refilled_by, :out, (q,)),
                            (kv_filled, :out, (KV_POINTS[:, :, 1],)))
        plain, kept = prepare(k; want), prepare_nonallocating(k; want)
        for _ in 1:3
            @test kv_flat(kept(args...)) ≈ kv_flat(plain(args...))
        end
    end
    plain, kept = prepare(kv_multiplied; want = :out), prepare_nonallocating(kv_multiplied; want = :out)
    for (spec, args) in ((kv_input_refilled, ([5.0, 6.0],)), (kv_input_added, ([1.0, 2.0], [5.0, 6.0])))
        @test prepare_nonallocating(spec; want = :out)(deepcopy(args)...) ==
              prepare(spec; want = :out)(deepcopy(args)...)
    end
    A, xs = [1.0 2.0; 3.0 4.0], [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    @test kept(A, xs) == plain(A, xs) == [1.0 2.0 3.0; 3.0 4.0 7.0]
    @test kv_bytes(kept, A, xs) == 0
    # A list goes back in, whole and entry by entry, and one statement makes the new
    # one and then reads the old. Other numbers in every call, so that an entry
    # overwritten too early shows.
    x = KV_POINTS[:, 1:2, 1]
    rows = prepare_nonallocating(kv_rows; want = :rows)
    @test rows(x) == prepare(kv_rows; want = :rows)(x)
    again = prepare_nonallocating(kv_rows_again; want = :out)
    @test kv_steps(again, ReactiveKernels._CollectEntriesStep) == 2
    for keep in (identity, copy)
        held = rows(x)
        for i in 1:4
            given = deepcopy(held)
            expected = prepare(kv_rows_again; want = :out)(given, i .* x)
            held, before = again(keep(held), i .* x)
            @test held == expected[1]
            @test before == expected[2]
        end
    end
    # What a kept value is stored over may be what it was made of, in any order.
    a, b = [1.0, 2.0], [3.0, 4.0]
    @test ReactiveKernels._kept_store((; a, b), (; a = b, b = a)) == (; a = [3.0, 4.0], b = [1.0, 2.0])
    c, d = [5.0, 6.0], [7.0]
    stored = ReactiveKernels._kept_store((; a, b), (; a = c, b = d))
    @test stored == (; a = c, b = d) && stored.a === a && stored.b !== d
end

@kernel kv_fails(q::Vector{Float64}, s::Float64) = begin
    energy = sum(abs2, q) * sqrt(s)
end
const kv_fails_slope = ad_value_and_gradient_kernel(kv_fails, AutoEnzyme(); active = :q, want = :energy)
@kernel kv_checked(q::Vector{Float64}, s::Float64) = begin
    value, slope = kv_fails_slope(q, s)
end
@kernel kv_outer(q::Vector{Float64}, b::Vector{Float64}) = begin
    out = begin
        total = 0.0
        for i in 1:2
            r = kv_swap(q, b)
            total += r.size * sum(abs2, r.first)
        end
        total
    end
end

@testset "what a program with kept values does besides" begin
    kept = prepare_nonallocating(kv_checked; want = (:value, :slope))
    # The kernel's own error, and the calls after it.
    @test_throws DomainError kept([1.0, 2.0], -1.0)
    @test kv_flat(kept([1.0, 2.0], 4.0)) ≈ [10.0, 4.0, 8.0]
    @test_throws DomainError kept([1.0, 2.0], -1.0)
    @test kv_flat(kept([1.0, 2.0], 4.0)) ≈ [10.0, 4.0, 8.0]
    # A program that is itself differentiated, prepared and not.
    q, b = [1.0, 2.0], [3.0, 5.0]
    outer = prepare_nonallocating(kv_outer; want = :out)
    prepared = prepare_ad(outer, AutoEnzyme(), q, b; active = :q)
    value, slope = ad_value_and_gradient(prepared, q, b)
    @test value ≈ 2 * 3 * 34 && slope ≈ fill(2 * 34.0, 2)
    @test DifferentiationInterface.gradient(x -> outer(x, b), AutoEnzyme(; function_annotation = Enzyme.Const), q) ≈ slope
end

# A kernel that gives back what it was given: its result is the caller's own array.
@kernel kv_same(x::Vector{Float64}) = begin
    y = x
    s = sum(x)
end
@kernel kv_same_or_new(x::Vector{Float64}, limit::Float64) = begin
    y = sum(x) > limit ? x : 2 .* x
    s = sum(x)
end
@kernel kv_best(points::Matrix{Float64}) = begin
    out = begin
        best = kv_same(points[:, 1])
        for k in axes(points, 2)
            r = kv_same(points[:, k])
            r.s > best.s && (best = r)
        end
        (best.y, best.s)
    end
end
@kernel kv_best_or_new(points::Matrix{Float64}, limit::Float64) = begin
    out = begin
        best = kv_same_or_new(points[:, 1], limit)
        for k in axes(points, 2)
            r = kv_same_or_new(points[:, k], limit)
            r.s > best.s && (best = r)
        end
        (best.y, best.s)
    end
end
@kernel kv_changed_after(x::Vector{Float64}) = begin
    out = begin
        total = 0.0
        for k in 1:3
            y = x .* k
            r = kv_same(y)
            y[1] += 1
            total += sum(r.y)
        end
        total
    end
end
@kernel kv_replaced(rows::Vector{@NamedTuple{a::Float64, b::Float64}}) = begin
    out = [(; a = rows[end + 1 - k].a, b = rows[1].a + k) for k in eachindex(rows)]
end
@testset "a result that is an argument, a list passed back in" begin
    points = [0.1 2.0 -1.0 0.7; 1.1 -0.4 0.3 0.6]
    for (k, args) in ((kv_best, (points,)), (kv_best_or_new, (points, 1.25)), (kv_changed_after, (points[:, 1],)))
        plain, kept = prepare(k; want = :out), prepare_nonallocating(k; want = :out)
        for a in (args, (2 .* args[1], args[2:end]...), args)
            @test kept(a...) == plain(a...)
        end
    end
    plain, kept = prepare(kv_replaced; want = :out), prepare_nonallocating(kv_replaced; want = :out)
    rows = [(; a = Float64(k), b = 0.0) for k in 1:3]
    @test kept(kept(rows)) == plain(plain(rows))
end

# An entry that the comprehension did not make stays the array it is.
@kernel kv_given(rows::Vector{Vector{Float64}}) = begin
    turned = [rows[end + 1 - k] for k in eachindex(rows)]
    named = [(; row = rows[k], total = sum(rows[k])) for k in eachindex(rows)]
    some = [sum(r) > 0 ? r : 2 .* r for r in rows]
    twice = 2 .* rows[1]
    shared = [twice for k in 1:2]
    stacked = stack(rows[k] for k in eachindex(rows))
end
@testset "a list of arrays that were given" begin
    rows = [[1.0, 2.0], [-3.0, 1.0], [5.0, 0.5]]
    turned, named = prepare_nonallocating(kv_given; want = :turned), prepare_nonallocating(kv_given; want = :named)
    some, shared = prepare_nonallocating(kv_given; want = :some), prepare_nonallocating(kv_given; want = :shared)
    stacked = prepare_nonallocating(kv_given; want = :stacked)
    @test kv_steps(stacked, ReactiveKernels._CollectEntriesStep) == 1
    for given in (rows, reverse(rows), rows)
        @test all(splat(===), zip(turned(given), reverse(given)))
        @test all(((entry, row),) -> entry.row === row && entry.total == sum(row), zip(named(given), given))
        @test all(((entry, row),) -> sum(row) > 0 ? entry === row : entry == 2 .* row, zip(some(given), given))
        a, b = shared(given)
        @test a === b == 2 .* given[1]
        @test stacked(given) == stack(given)
    end
end

# The number of entries is an input of each pass.
@kernel kv_rows_of_lengths(x::Vector{Float64}, b::Vector{Float64}, lengths::Vector{Int}) = begin
    out = begin
        out = zeros(length(lengths))
        for k in eachindex(lengths)
            value, slope = kv_slope(x[1:lengths[k]], b[1:lengths[k]], 2.0)
            out[k] = value + sum(abs2, slope)
        end
        out
    end
end
@testset "a kept gradient and other sizes, dispatch, and values that are not finite" begin
    x, b = collect(0.5:0.5:3.0), collect(3.0:-0.5:0.5)
    plain, kept = prepare(kv_rows_of_lengths; want = :out), prepare_nonallocating(kv_rows_of_lengths; want = :out)
    for lengths in ([4, 4, 4], [4, 1, 6, 6, 0, 4], fill(2, 300), [2, 2, 4])
        @test kept(x, b, lengths) == plain(x, b, lengths)
    end
    @test kv_bytes(kept, x, b, fill(4, 300)) < 10_000 < kv_bytes(plain, x, b, fill(4, 300))
    # No call of the program is dispatched while it runs.
    checked = prepare_nonallocating(kv_rows_of_lengths; want = :out, type_stability = :error, type_stability_level = :rk)
    @test checked(x, b, [4, 4]) == plain(x, b, [4, 4])
    for x1 in (NaN, Inf, 0.5)
        y = [x1; x[2:end]]
        @test isequal(kept(y, b, [4, 4]), plain(y, b, [4, 4]))
    end
end

# A branch that gives several names, one arm of which never returns: the names have the
# types of the other arm, so the arrays of the loop are kept.
kv_stop(v) = throw(DomainError(v, "too large"))
kv_after(total, check) = total
for (name, arm) in ((:kv_by_error, :(error("too large"))), (:kv_by_message, :(error("too large: ", v))),
                    (:kv_by_throw, :(throw(DomainError(v, "too large")))), (:kv_by_helper, :(kv_stop(v))))
    @eval @kernel $name(y::Vector{Float64}) = lp = begin
        kept = zeros(Float64, length(y))
        s = 0.0
        check = nothing
        for k in 1:length(y)
            v = y[k]
            (c, w) = if v < 5
                (nothing, v)
            else
                $arm
            end
            kept[k] = w * s
            s = s + v
            check = c
        end
        r = 0.0
        for k in 1:length(y)
            r += kept[k]
        end
        kv_after(r, check)
    end
end
@testset "an arm that never returns has no type (kernel $k)" for (k, kernel) in
        enumerate((kv_by_error, kv_by_message, kv_by_throw, kv_by_helper))
    plain = prepare(kernel; want = :lp)
    for n in (0, 1, 4, 400)
        y = [sin(1.0i) for i in 1:n]
        kept = prepare_nonallocating(kernel, y; want = :lp)
        @test kept(y) == plain(y)
        @test kv_bytes(kept, y) == 0
        # The arm still throws what it threw.
        n > 1 && @test_throws (k <= 2 ? ErrorException : DomainError) kept([y[1:end-1]; 6.0])
        @test kept(y) == plain(y)
    end
end

# In its arm `kv_stop` is another function, which returns.
kv_pair(v) = (nothing, 2)
@kernel kv_by_its_own_name(y::Vector{Float64}) = lp = begin
    kept = zeros(Float64, length(y))
    s = 0.0
    for k in 1:length(y)
        v = y[k]
        (c, w) = if v < 5
            (nothing, v)
        else
            kv_stop = kv_pair
            kv_stop(v)
        end
        kept[k] = w * v
        s = s + kept[k]
    end
    s
end
@testset "an arm whose function has the name of one that never returns" begin
    plain = prepare(kv_by_its_own_name; want = :lp)
    for y in (Float64[], [1.0, 2.0], [1.0, 6.0, 2.0], [6.0, 7.0])
        kept = prepare_nonallocating(kv_by_its_own_name, y; want = :lp)
        @test kept(y) === plain(y) === sum(v < 5 ? v * v : 2v for v in y; init = 0.0)
    end
end
