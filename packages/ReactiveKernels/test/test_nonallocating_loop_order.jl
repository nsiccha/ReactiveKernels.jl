# A loop body that `prepare_nonallocating` runs over reused buffers: names that
# are assigned more than once, `local` names and loop variables like `(i, x)`.
# Every program here gives a wrong number if a buffer is written while something
# can still read the array it held.
using ReactiveKernels, DifferentiationInterface, MutatingFunctions, Test
import Enzyme

@kernel lo_spring(a::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    energy = s * sum(abs2, a .- b) / 2
end
const lo_slope = ad_value_and_gradient_kernel(lo_spring, AutoEnzyme(); active = :a, want = :energy)
@kernel lo_moved(a::Vector{Float64}, b::Vector{Float64}) = begin
    y = a .- 2 .* b
    s = sum(abs2, a) - b[1]
end

# --- the first value of a name is no longer read --------------------------------

# The product reads `x` while it writes, and `x` is the column then, not the
# product of the pass before.
@kernel lo_product(points::Matrix{Float64}, A::Matrix{Float64}) = begin
    out = begin
        out = zeros(size(points, 2))
        for k in axes(points, 2)
            x = points[:, k]
            x = A * x
            out[k] = sum(abs2, x)
        end
        out
    end
end
# The same with a name that lives across the passes.
@kernel lo_carried(points::Matrix{Float64}, A::Matrix{Float64}) = begin
    out = begin
        x = zeros(size(points, 1))
        for k in axes(points, 2)
            x = x .+ points[:, k]
            x = A * x
            x = x ./ 2
        end
        x
    end
end
@kernel lo_two_calls(points::Matrix{Float64}, b::Vector{Float64}) = begin
    out = begin
        out = zeros(size(points, 2))
        for k in axes(points, 2)
            r = lo_moved(points[:, k], b)
            r = lo_moved(r.y, b)
            out[k] = r.s
        end
        out
    end
end
@kernel lo_two_slopes(points::Matrix{Float64}, b::Vector{Float64}) = begin
    out = begin
        out = zeros(size(points, 2))
        for k in axes(points, 2)
            value, x = lo_slope(points[:, k], b, 2.0)
            value, x = lo_slope(x, b, 3.0)
            out[k] = value + sum(x)
        end
        out
    end
end
# Another type from the second assignment on.
@kernel lo_retyped(points::Matrix{Float64}) = begin
    out = begin
        out = zeros(size(points, 2))
        for k in axes(points, 2)
            x = 2 .* points[:, k]
            x = sum(x) * x[1]
            out[k] = x
        end
        out
    end
end
# An input, and then the body's own copy, which the loop writes into.
@kernel lo_own_copy(q::Vector{Float64}, n::Int) = begin
    out = begin
        total = 0.0
        for k in 1:n
            x = q
            total += sum(x)
            x = copy(x)
            x[1] = k
            total += sum(x)
        end
        total
    end
end

# --- the first value is still read ------------------------------------------------

# From the second inner pass on, the product reads what it made before.
@kernel lo_powers(points::Matrix{Float64}, A::Matrix{Float64}) = begin
    out = begin
        out = zeros(size(points))
        for k in axes(points, 2)
            x = points[:, k]
            for t in 1:3
                x = A * x
            end
            out[:, k] = x
        end
        out
    end
end
# Each pass reads the array of the pass before under another name.
@kernel lo_before(points::Matrix{Float64}) = begin
    out = begin
        out = zeros(size(points))
        before = zeros(size(points, 1))
        for k in axes(points, 2)
            x = 2 .* points[:, k]
            out[:, k] = x .- before
            before = x
        end
        out
    end
end
# Only a pass that takes the branch keeps its array.
@kernel lo_best(points::Matrix{Float64}) = begin
    out = begin
        best = points[:, 1]
        for k in axes(points, 2)
            x = 3 .* points[:, k]
            sum(x) > sum(best) || continue
            best = x
        end
        best
    end
end
# The array of the pass that ends the loop, or the one of the pass before it.
@kernel lo_ended(points::Matrix{Float64}, limit::Float64) = begin
    out = begin
        last = zeros(size(points, 1))
        kept = zeros(size(points, 1))
        for k in axes(points, 2)
            x = 2 .* points[:, k]
            last = x
            if sum(x) > limit
                break
            end
            last = x .+ 1
            kept = last
        end
        last .+ 10 .* kept
    end
end
# Two names trade their arrays in every pass.
@kernel lo_traded(points::Matrix{Float64}) = begin
    out = begin
        a = zeros(size(points, 1))
        b = ones(size(points, 1))
        for k in axes(points, 2)
            c = a .+ points[:, k]
            a = b
            b = c
        end
        a .- 2 .* b
    end
end

# --- `local` ------------------------------------------------------------------------

@kernel lo_local(points::Matrix{Float64}, b::Vector{Float64}) = begin
    out = begin
        out = zeros(size(points, 2))
        for k in axes(points, 2)
            local x = points[:, k]
            local y, z
            y = x .- b
            z = sum(abs2, y)
            out[k] = z
        end
        out
    end
end
# The loop's own `x` and `total` are not the names outside it.
@kernel lo_hidden(points::Matrix{Float64}) = begin
    out = begin
        x = ones(size(points, 1))
        total = 100.0
        for k in axes(points, 2)
            total += 1
            for t in 1:2
                local x, total = 2 .* points[:, k], 0.0
                total += sum(x)
                x[1] = total
            end
            if k > 1
                local w = 5.0
                total += w
            end
        end
        total + sum(x)
    end
end

# --- `for (i, x) in …` ----------------------------------------------------------------

@kernel lo_enumerated(points::Matrix{Float64}, xs::Vector{Float64}) = begin
    out = begin
        out = zeros(length(xs))
        for (i, x) in enumerate(xs)
            y = points[:, i] .- x
            out[i] = sum(abs2, y)
        end
        out
    end
end
@kernel lo_zipped(points::Matrix{Float64}, xs::Vector{Float64}, ys::Vector{Float64}) = begin
    out = begin
        out = zeros(length(xs))
        for (i, (x, _)) in enumerate(zip(xs, ys)), (j, y) in enumerate(ys)
            x = x + j
            z = points[:, i] .* x .- y
            out[i] += sum(abs2, z)
        end
        out
    end
end
# Every pass over `j` starts with the `i` of the loop, whatever the last assigned.
@kernel lo_two_ranges(points::Matrix{Float64}) = begin
    out = begin
        out = zeros(size(points, 1))
        for i in 1:size(points, 1), j in 1:3
            w = i .* points[:, j]
            out[i] += sum(w)
            i = 1
        end
        out
    end
end

# `_` beside a variable that the innermost pass gets anew.
@kernel lo_blank(points::Matrix{Float64}, xs::Vector{Float64}) = begin
    out = begin
        out = zeros(length(xs))
        for (i, _) in enumerate(xs), j in 1:2
            a, _ = (points[1, i], 0.0)
            y = a .* points[:, i]
            out[i] += sum(y)
            i = j
        end
        out
    end
end

# --- the loop runs over an array ----------------------------------------------------

# The loop reads the first `y` to its end, and so does the next loop over `k`.
@kernel lo_over_own(q::Vector{Float64}, n::Int) = begin
    out = begin
        total = 0.0
        y = copy(q)
        for k in 1:n
            for yi in y
                y = y .* 0.5
                total += yi
            end
        end
        total + sum(y)
    end
end
@kernel lo_over_counted(q::Vector{Float64}, n::Int) = begin
    out = begin
        total = 0.0
        y = copy(q)
        for k in 1:n
            for (i, (yi, _)) in enumerate(zip(y, q))
                y = y .- i * yi
                i == 3 && break
                total += yi
            end
        end
        total + sum(y)
    end
end
# What it runs over may be an earlier result.
@kernel lo_over_input(v::Vector{Float64}, b::Vector{Float64}) = begin
    out = begin
        y = zeros(length(v))
        for (i, vi) in enumerate(v)
            y = y .+ i * vi .+ b
        end
        y
    end
end
# Loops that end early, with an array that lives across the passes.
@kernel lo_trials(points::Matrix{Float64}, limit::Float64) = begin
    out = begin
        total = 0.0
        x = points[:, 1]
        k = 0
        while k < size(points, 2)
            k += 1
            x = x .+ points[:, k]
            for trial in 1:4
                before = x
                x = x ./ 2
                sum(abs2, x) < limit && break
                trial == 2 && continue
                total += sum(before) - sum(x)
            end
            sum(x) > limit && continue
            total += sum(x)
        end
        total
    end
end

# The entries are arrays the body made, and a pass keeps one of them.
@kernel lo_entries(points::Matrix{Float64}) = begin
    out = begin
        rows = [k .* points[:, k] for k in axes(points, 2)]
        best = zeros(size(points, 1))
        for (k, row) in enumerate(rows)
            sum(row) > sum(best) && (best = row)
        end
        2 .* best
    end
end

# The same in a comprehension, of numbers and of arrays.
@kernel lo_collected(points::Matrix{Float64}, xs::Vector{Float64}) = begin
    out = begin
        numbers = [i * x for (i, x) in enumerate(xs)]
        rows = [x .* points[:, i] for (i, x) in enumerate(numbers)]
        total = 0.0
        for (i, row) in enumerate(rows)
            total += i * sum(row) + numbers[i]
        end
        total
    end
end

# --- the loop's array is the result -----------------------------------------------

# The caller may pass the last result back in as `q`, which every pass reads, or as
# `b`. The loop would then write over it.
@kernel lo_descent(q::Vector{Float64}, b::Vector{Float64}, rate::Float64) = begin
    out = begin
        x = copy(q)
        for k in 1:5
            value, slope = lo_slope(x, b, 2.0)
            x = x .- rate .* slope .+ q ./ 8
        end
        x
    end
end
# Two results, and none of the passes made them if there are no passes.
@kernel lo_leaps(q::Vector{Float64}, p::Vector{Float64}, h::Float64, n::Int) = begin
    out = begin
        x = q
        m = copy(p)
        for k in 1:n
            m = m .- h .* x
            x = x .+ h .* m .+ p ./ 8
        end
        (x, m, n)
    end
end

# Integers, which `copy` alone would not check against the other input.
@kernel lo_counts(q::Vector{Int}, r::Vector{Int}, n::Int) = begin
    out = begin
        x = copy(q)
        for k in 1:n
            x = x .+ q
        end
        (x, r)
    end
end
@kernel lo_first_count(q::Vector{Int}, r::Vector{Int}) = begin
    out = begin
        x = copy(q)
        x[1] = 0
        (x, sum(r))
    end
end

# A broadcast whose cells read a whole array: in a `Ref`, a list or a closure.
lo_shifted(a, v) = a + sum(v)
@kernel lo_whole(q::Vector{Float64}, v::Vector{Float64}) = begin
    y = lo_shifted.(q, Ref(v))
end
@kernel lo_listed(q::Vector{Float64}, v::Vector{Float64}, rows::Vector{Vector{Float64}}) = begin
    y = lo_shifted.(q, rows)
end
@kernel lo_captured(q::Vector{Float64}, v::Vector{Float64}) = begin
    y = (a -> a + sum(v)).(q)
end
@kernel lo_number(q::Vector{Float64}, s::Float64) = begin
    y = lo_shifted.(q, Ref(s))
end
@traceable function lo_damped(s, n)
    x = copy(s)
    for k in 1:n
        x = x .* 0.9
    end
    x
end
@kernel lo_scanned(start::Vector{Float64}, xs::Vector{Float64}, n::Int) = begin
    out = scan(xs; init = start) do s, x
        t = lo_damped(s, n)
        (t, sum(s) + x * sum(t))
    end
end
# Helpers whose loop gives a name an array of any pass, made by several steps.
@traceable function lo_swapped(s, n)
    x, y = copy(s), 0.5 .* s
    for k in 1:n
        z = x .+ 0.1
        x = y
        y = z
    end
    x
end
@traceable function lo_swapped_sum(s, n)
    x, y = copy(s), 0.5 .* s
    for k in 1:n
        z = x .+ 0.1
        x = y
        y = z
    end
    x .+ y
end
@traceable function lo_branched(s, n)
    x = copy(s)
    for k in 1:n
        if isodd(k)
            x = x .* 0.9
        else
            x = x .+ 0.25
        end
    end
    x
end
@traceable function lo_twice(s, n)
    x = copy(s)
    for k in 1:n
        for l in 1:2
            x = x .* 0.9
        end
        x = x .+ 0.5
    end
    x
end
@traceable function lo_uncopied(s, n)
    x = s
    for k in 1:n
        x = x .* 0.9
    end
    x
end
@traceable function lo_renamed(s, n)
    x, y = copy(s), 0.5 .* s
    for k in 1:n
        x = x .* 0.9
        y = x
    end
    y
end
@traceable function lo_totalled(s, n)
    x, total = copy(s), 0.0
    for k in 1:n
        x = x .* 0.9
        total += sum(x)
    end
    x .+ total
end
@traceable function lo_whiled(s, n)
    x, k = copy(s), 0
    while k < n
        x = x .* 0.9
        k += 1
    end
    x
end
# The loop is left in the middle of a pass.
@traceable function lo_broken(s, n)
    x = copy(s)
    for k in 1:n
        x = x .* 0.9
        k == 2 && break
        x = x .+ 0.5
    end
    x
end
@traceable function lo_continued(s, n)
    x = copy(s)
    for k in 1:n
        x = x .* 0.9
        isodd(k) && continue
        x = x .+ 0.5
    end
    x
end
@traceable function lo_broken_inner(s, n)
    x = copy(s)
    for k in 1:n
        for l in 1:3
            x = x .* 0.9
            l == 2 && break
            x = x .+ 0.5
        end
    end
    x
end
@traceable function lo_recorded(s, n)
    x, w = copy(s), zeros(5)
    for k in 1:n
        x = x .* 0.9
        w[k] = sum(x)
        k == 2 && break
        x = x .+ 0.5
    end
    x .+ sum(w)
end
# A scan that still reads its state after `next`, an expression of `s` and `n`,
# has made the next one.
lo_after(next) = @eval @kernel $(gensym(:lo_after))(start::Vector{Float64}, xs::Vector{Float64}, n::Int) = begin
    out = scan(xs; init = start) do s, x
        t = $next
        (t, sum(s) + x * sum(t))
    end
end
@kernel lo_second_name(start::Vector{Float64}, xs::Vector{Float64}, n::Int) = begin
    out = scan(xs; init = start) do s, x
        r = s
        t = lo_damped(s, n)
        (t, sum(r) + x * sum(t))
    end
end
@kernel lo_two_back(start::Vector{Float64}, xs::Vector{Float64}, n::Int) = begin
    out = scan(xs; init = (; a = start, b = start)) do s, x
        t = lo_damped(s.a, n)
        ((; a = t, b = s.a), sum(s.b) + x * sum(t) + 2 * sum(s.a))
    end
end
@kernel lo_all_kept(start::Vector{Float64}, xs::Vector{Float64}, n::Int) = begin
    out = scan(xs; init = start) do s, x
        t = lo_damped(s, n)
        (t, t)
    end
end
@kernel lo_all_kept_fused(start::Vector{Float64}, xs::Vector{Float64}, n::Int) = begin
    out = scan(xs; init = start) do s, x
        t = lo_damped(s .* 0.5, n)
        (t, t)
    end
end
@kernel lo_cells(start::Vector{Float64}, xs::Vector{Float64}, n::Int) = begin
    out = plate(xs, Ref(start), Ref(n)) do x, s, m
        lo_damped(s .* x, m)
    end
end
@kernel lo_named_cells(start::Vector{Float64}, xs::Vector{Float64}, n::Int) = begin
    out = plate(xs, Ref(start), Ref(n)) do x, s, m
        c = s .* x
        lo_damped(c, m)
    end
end
# How the state is made, and whether a warm call allocates nothing.
const LO_AFTER = (
    (lo_after(:(lo_damped(s, n))), true), (lo_after(:(lo_damped(s, n) .* 2)), true),
    (lo_after(:(lo_damped(s .* 0.5, n))), true), (lo_after(:(lo_swapped_sum(s, n))), false),
    (lo_after(:(lo_swapped(s, n))), false), (lo_after(:(lo_swapped(s .* 0.5, n))), false),
    (lo_after(:(lo_branched(s, n))), true), (lo_after(:(lo_branched(s .* 0.5, n))), true),
    (lo_after(:(lo_twice(s, n))), true), (lo_after(:(lo_uncopied(s, n))), false),
    (lo_after(:(lo_uncopied(s .* 0.5, n))), true), (lo_after(:(lo_renamed(s, n))), true),
    (lo_after(:(lo_totalled(s, n))), true), (lo_after(:(lo_whiled(s, n))), false),
    (lo_after(:(lo_broken(s, n))), true), (lo_after(:(lo_broken(s .* 0.5, n))), true),
    (lo_after(:(lo_continued(s, n))), true), (lo_after(:(lo_broken_inner(s, n))), true),
    (lo_after(:(lo_recorded(s, n))), false),
    (lo_after(:([0.5 * s[i] + x for i in eachindex(s)])), true),
    (lo_after(:([begin w = s[i]; w > 0 && (w = 0.5 * w); w + x end for i in eachindex(s)])), true),
    (lo_second_name, true), (lo_two_back, false), (lo_all_kept, false), (lo_all_kept_fused, false),
    (lo_cells, true), (lo_named_cells, true))

# `end` and `begin` of a list, of its rows and in a store.
@kernel lo_from_end(rows::Vector{Vector{Float64}}) = begin
    out = begin
        x = copy(rows[begin])
        for k in eachindex(rows)
            row = rows[end + 1 - k]
            x = 0.5 .* x .+ row
            x[end] += row[begin + 1]
        end
        x
    end
end

# An entry of a list inside a larger expression.
@kernel lo_list_entries(rows::Vector{Vector{Float64}}, A::Matrix{Float64}) = begin
    out = begin
        x = 2 .* rows[1]
        for k in eachindex(rows)
            y = A * rows[k]
            x = 0.5 .* x .+ rows[k] .* y
        end
        x
    end
end

# The caller's `@inbounds` does not reach into a helper it calls.
@traceable lo_pick(rows, k) = rows[k]
@traceable function lo_picked(rows, n)
    x = zeros(length(rows[1]))
    for k in 1:n
        @inbounds r = lo_pick(rows, k)
        x = x .+ r
    end
    x
end
@traceable lo_window(x, k) = view(x, k:k+1)
@traceable function lo_windowed(x, n)
    s = zeros(2)
    for k in 1:n
        @inbounds r = lo_window(x, k)
        s = s .+ r
    end
    s
end
@kernel lo_window_sum(x::Vector{Float64}, n::Int) = begin
    out = lo_windowed(x, n)
end
@traceable function lo_shrunk(x, tol)
    r = copy(x)
    @inbounds while sum(r) > tol
        r = 0.5 .* r
    end
    sum(r)
end
@kernel lo_shrunk_sum(x::Vector{Float64}, tol::Float64) = begin
    out = lo_shrunk(x, tol)
end
@kernel lo_picked_rows(rows::Vector{Vector{Float64}}, n::Int) = begin
    out = lo_picked(rows, n)
end

lo_flat(x) = x isa Union{Tuple,AbstractVector{<:AbstractVector}} ? reduce(vcat, map(lo_flat, x)) : vec(collect(Float64, x))
lo_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))
const LO_POINTS = [sin(i + 2j) for i in 1:4, j in 1:6]
const LO_MATRIX = [cos(i * j) for i in 1:4, j in 1:4]
const LO_B = cos.(1:4)
const LO_XS = LO_POINTS[1, :]

@testset "a loop body reuses the arrays no name can still read" begin
    # Whether a warm call allocates nothing.
    cases = ((lo_product, (LO_POINTS, LO_MATRIX), true), (lo_carried, (LO_POINTS, LO_MATRIX), true),
             (lo_two_calls, (LO_POINTS, LO_B), true), (lo_two_slopes, (LO_POINTS, LO_B), true),
             (lo_retyped, (LO_POINTS,), true), (lo_own_copy, (LO_B, 3), true),
             (lo_powers, (LO_POINTS, LO_MATRIX), false), (lo_before, (LO_POINTS,), false),
             (lo_best, (LO_POINTS,), false), (lo_ended, (LO_POINTS, 2.0), false),
             (lo_ended, (LO_POINTS, 100.0), false), (lo_traded, (LO_POINTS,), false),
             (lo_local, (LO_POINTS, LO_B), true), (lo_hidden, (LO_POINTS,), true),
             (lo_enumerated, (LO_POINTS, LO_XS), true), (lo_zipped, (LO_POINTS, LO_XS, LO_B), true),
             (lo_two_ranges, (LO_POINTS,), true), (lo_blank, (LO_POINTS, LO_XS), true), (lo_over_own, (LO_B, 2), false),
             (lo_over_counted, (LO_B, 3), false), (lo_trials, (LO_POINTS, 0.3), false),
             (lo_trials, (LO_POINTS, 100.0), false), (lo_entries, (LO_POINTS,), true), (lo_collected, (LO_POINTS, LO_XS), true))
    for (k, args, nothing_allocated) in cases
        plain, kept = prepare(k; want = :out), prepare_nonallocating(k; want = :out)
        given = deepcopy(args)
        # Every call at other numbers, so that a value of an earlier call shows.
        for scale in (1.0, -0.5, 2.0)
            now = map(x -> x isa Array ? scale .* x : x, args)
            @test kept(now...) ≈ plain(now...) rtol = 1e-14
        end
        @test isequal(args, given)
        nothing_allocated && @test lo_bytes(kept, args...) == 0
    end
end

@testset "a loop's array is the result, and goes back in" begin
    q, b = LO_POINTS[:, 1], LO_B
    for (k, rest) in ((lo_descent, (0.1,)), (lo_leaps, (0.1, 5)), (lo_leaps, (0.1, 0)))
        plain, kept = prepare(k; want = :out), prepare_nonallocating(k; want = :out)
        array(x) = x isa Tuple ? first(x) : x
        @test lo_flat(kept(q, b, rest...)) ≈ lo_flat(plain(q, b, rest...))
        @test lo_bytes(kept, q, b, rest...) == 0
        once = copy(array(plain(q, b, rest...)))
        # What the caller holds is the program's own array, not one of the loop's.
        held = array(kept(q, b, rest...))
        @test lo_flat(kept(held, b, rest...)) ≈ lo_flat(plain(once, b, rest...))
        held = array(kept(q, b, rest...))
        @test lo_flat(kept(q, held, rest...)) ≈ lo_flat(plain(q, once, rest...))
        held = array(kept(q, b, rest...))
        @test lo_flat(kept(held, held, rest...)) ≈ lo_flat(plain(once, once, rest...))
        @test q == LO_POINTS[:, 1] && b == cos.(1:4)
    end
    plain, kept = prepare(lo_over_input; want = :out), prepare_nonallocating(lo_over_input; want = :out)
    @test kept(q, b) ≈ plain(q, b)
    @test lo_bytes(kept, q, b) == 0
    @test kept(kept(q, b), b) ≈ plain(plain(q, b), b)
    @test kept(q, kept(q, b)) ≈ plain(q, plain(q, b))
    # Integers: the last result comes back as either input.
    for (k, rest) in ((lo_counts, (2,)), (lo_first_count, ()))
        plain, kept = prepare(k; want = :out), prepare_nonallocating(k; want = :out)
        i, j = [1, 2, 3], [7, 8, 9]
        once = copy(first(plain(i, j, rest...)))
        @test lo_flat(kept(first(kept(i, j, rest...)), j, rest...)) == lo_flat(plain(once, j, rest...))
        @test lo_flat(kept(j, first(kept(i, j, rest...)), rest...)) == lo_flat(plain(j, once, rest...))
        held = first(kept(i, j, rest...))
        @test lo_flat(kept(held, held, rest...)) == lo_flat(plain(once, once, rest...))
        @test lo_bytes(kept, i, j, rest...) == 0
    end
    # A broadcast that reads an earlier result as a whole.
    for k in (lo_whole, lo_captured)
        plain, kept = prepare(k; want = :y), prepare_nonallocating(k; want = :y)
        @test kept(q, kept(q, b)) ≈ plain(q, plain(q, b))
        held = kept(q, b)
        @test kept(held, held) ≈ plain(plain(q, b), plain(q, b))
    end
    # No more than the `Ref` itself.
    @test lo_bytes(prepare_nonallocating(lo_whole; want = :y), q, b) <= 16
    @test lo_bytes(prepare_nonallocating(lo_number; want = :y), q, 2.0) <= 16
    plain, kept = prepare(lo_listed; want = :y), prepare_nonallocating(lo_listed; want = :y)
    rows = [q, b, 2q, 3b]
    @test lo_bytes(kept, q, b, rows) == 0
    @test kept(q, b, [q, kept(q, b, rows), q, b]) ≈ plain(q, b, [q, plain(q, b, rows), q, b])
    # A helper with a loop makes the next state of a scan, which still reads the last.
    plain, kept = prepare(lo_scanned; want = :out), prepare_nonallocating(lo_scanned; want = :out)
    for n in (0, 2, 3)
        @test kept(q, b, n) ≈ plain(q, b, n)
    end
    @test lo_bytes(kept, q, b, 3) == 0
end

@testset "a scan's state survives the loop of a helper that makes the next one" begin
    q, xs = LO_POINTS[:, 1], cos.(1:5)
    for (k, nothing_allocated) in LO_AFTER
        plain, kept = prepare(k; want = :out), prepare_nonallocating(k; want = :out)
        for n in 0:4
            @test lo_flat(kept(q, xs, n)) ≈ lo_flat(plain(q, xs, n)) rtol = 1e-14
        end
        nothing_allocated && @test lo_bytes(kept, q, xs, 3) == 0
    end
end

@testset "a loop reads the entries of a list, also from the end" begin
    rows = [LO_POINTS[:, k] for k in 1:3]
    plain, kept = prepare(lo_from_end; want = :out), prepare_nonallocating(lo_from_end; want = :out)
    for now in (rows, reverse(rows), rows[1:1], rows)
        @test kept(now) ≈ plain(now) rtol = 1e-14
        @test lo_bytes(kept, now) == 0
    end
    # The last result comes back in as a row the loop reads after its first store.
    once, held = plain(rows), kept(rows)
    @test held == once
    @test kept([rows[1], held]) ≈ plain([rows[1], once]) rtol = 1e-14
    plain, kept = prepare(lo_list_entries; want = :out), prepare_nonallocating(lo_list_entries; want = :out)
    for now in (rows, reverse(rows), rows[1:1], rows)
        @test kept(now, LO_MATRIX) ≈ plain(now, LO_MATRIX) rtol = 1e-14
        @test lo_bytes(kept, now, LO_MATRIX) == 0
    end
    once, held = plain(rows, LO_MATRIX), kept(rows, LO_MATRIX)
    for order in (identity, reverse)
        @test kept(order([rows[1], held]), LO_MATRIX) ≈ plain(order([rows[1], once]), LO_MATRIX) rtol = 1e-14
        held = kept(rows, LO_MATRIX)
    end
    plain, kept = prepare(lo_picked_rows; want = :out), prepare_nonallocating(lo_picked_rows; want = :out)
    @test kept(rows, 3) == plain(rows, 3)
    @test lo_bytes(kept, rows, 3) == 0
    @test_throws BoundsError plain(rows, 4)
    @test_throws BoundsError kept(rows, 4)
    plain, kept = prepare(lo_window_sum; want = :out), prepare_nonallocating(lo_window_sum; want = :out)
    x = [1.0, 2.0, 4.0]
    @test kept(x, 2) == plain(x, 2) == [3.0, 6.0]
    @test lo_bytes(kept, x, 2) == 0
    @test_throws BoundsError plain(x, 3)
    @test_throws BoundsError kept(x, 3)
    plain, kept = prepare(lo_shrunk_sum; want = :out), prepare_nonallocating(lo_shrunk_sum; want = :out)
    @test kept([8.0, 9.0], 1.0) == plain([8.0, 9.0], 1.0)
    @test lo_bytes(kept, [8.0, 9.0], 1.0) == 0
    @test rows == [LO_POINTS[:, k] for k in 1:3]
end
