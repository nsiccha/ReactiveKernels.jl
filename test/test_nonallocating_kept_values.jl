# What `prepare_nonallocating` keeps beyond one array per step: the prepared
# gradient of an `ad_value_and_gradient_kernel` a program calls, the program of a
# kernel a loop calls, and the records a comprehension collects.
using ReactiveKernels, DifferentiationInterface, MutatingFunctions, Test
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

@testset "a kept value is never read after it was overwritten" begin
    q, b = KV_POINTS[:, 1, 1], KV_ANCHORS[:, 1]
    # The derivative of the last call as an input of the next.
    plain, kept = prepare(kv_step; want = (:value, :slope, :moved)), prepare_nonallocating(kv_step; want = (:value, :slope, :moved))
    first_slope = copy(kept(q, b, 2.0)[2])
    again = kept(q, b, 2.0)[2]
    @test kv_flat(kept(again, b, 2.0)) ≈ kv_flat(plain(first_slope, b, 2.0))
    @test kv_flat(kept(q, copy(b), 2.0)) ≈ kv_flat(plain(q, b, 2.0))
    for (k, want, args) in ((kv_previous, :out, (KV_POINTS[:, :, 1], b)), (kv_turns, :out, (q, b)),
                            (kv_changed, :out, (q,)), (kv_filled, :out, (KV_POINTS[:, :, 1],)))
        plain, kept = prepare(k; want), prepare_nonallocating(k; want)
        for _ in 1:3
            @test kv_flat(kept(args...)) ≈ kv_flat(plain(args...))
        end
    end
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
