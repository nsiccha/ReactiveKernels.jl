module BoundLoopTests
using ReactiveKernels, Enzyme, Test

# A `for` loop over bound data: what reads the data only is computed once, when the
# data is bound, and the loop reads it from an array.

const V = Vector{Float64}
const calls = Ref(0)
counted_log(x) = (calls[] += 1; log(x))
# The arrays and numbers that a prepared kernel keeps beside the data it was given.
kept(f, data...) = filter(c -> c !== nothing && !(c isa Bool) && !any(d -> d === c, data), collect(Any, f.constants))
# What a call throws, with the number or the place that it names.
function thrown(f, x...)
    try
        f(x...)
    catch err
        return err isa DomainError ? (DomainError, err.val) : err isa BoundsError ? (BoundsError, err.i) : err
    end
    "nothing thrown"
end
slope(f, x...) = only(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Active.(x)...))

@kernel by_loop(y::V, m::Float64, s::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += -((log(y[i]) - m) / s)^2 / 2 - log(y[i]) - log(s)
        end
        t
    end
end
plain(y, m, s) = (t = 0.0; for i in eachindex(y); t += -((log(y[i]) - m) / s)^2 / 2 - log(y[i]) - log(s); end; t)

@testset "a term of the data is computed at binding, once" begin
    y = [0.5, 1.5, 2.5, 0.1]
    f = prepare(by_loop; want = :lp, bound = (; y), type_stability = :error)
    @test f(0.3, 1.2) ≈ plain(y, 0.3, 1.2) rtol = 1e-15
    @test kept(f, y) == [log.(y)]
    @test y == [0.5, 1.5, 2.5, 0.1]
    @test all(isapprox.(slope(f, 0.3, 1.2), slope((m, s) -> plain(y, m, s), 0.3, 1.2); rtol = 1e-13))
end
@testset "no rows" begin
    f = prepare(by_loop; want = :lp, bound = (; y = Float64[]))
    @test f(0.3, 1.2) === 0.0
    # Plain Julia does not reach `log(s)` without a row.
    @test f(0.3, -1.0) === 0.0
end

# The loop in a generated gradient can name its row count before the loop.
@kernel named_row_count(y::V, m::Float64) = begin
    lp::Float64 = begin
        n = length(eachindex(y))
        t = 0.0
        for i in 1:n
            t += m * log(y[i])
        end
        t
    end
end
@testset "a named row count from eachindex" begin
    for rows in (0, 3, 1000)
        y = [0.5 + mod(i, 7) for i in 1:rows]
        f = prepare(named_row_count; want = :lp, bound = (; y), type_stability = :error)
        @test kept(f, y) == [log.(y)]
        @test f(0.7) ≈ 0.7 * sum(log.(y))
        @test only(slope(f, 0.7)) ≈ sum(log.(y))
        push!(y, 1.0)
        @test_throws DimensionMismatch f(0.7)
    end
    bad = prepare(named_row_count; want = :lp, bound = (; y = [1.0, -1.0]))
    @test thrown(bad, 0.7) == (DomainError, -1.0)
end

# A step with several results, as the loop of a gradient has them.
@kernel two_results(y::V, a::Float64) = begin
    (s, q) = begin
        n = length(y)
        t = 0.0
        for k in 1:n
            t += log(y[k]) * a
        end
        (t, a^2)
    end
    lp::Float64 = s + q
end
@testset "a loop in a step with two results, $rows rows" for rows in (0, 3, 40)
    y = [0.5 + mod(i, 7) for i in 1:rows]
    f = prepare(two_results; want = :lp, bound = (; y))
    @test kept(f, y) == [log.(y)]
    for a in (0.7, -0.4)
        @test f(a) ≈ sum(log.(y)) * a + a^2 rtol = 1e-13
        @test only(slope(f, a)) ≈ sum(log.(y)) + 2a rtol = 1e-13
    end
end

# The count used in a gradient over several sequences. A different length of
# one sequence fails the first check. Resizing all of them fails the table check.
common_length(n, x) = length(x) == n ? n : throw(DimensionMismatch("different lengths"))
@kernel several_rows(y::V, x::V, z::V, m::Float64) = begin
    lp::Float64 = begin
        n = common_length(common_length(length(y), x), z)
        t = 0.0
        for i in 1:n
            t += m * log(y[i])
        end
        t
    end
end
@testset "a nested row count stays in the call" begin
    y = [0.5, 1.5, 2.5]
    x, z = copy(y), copy(y)
    f = prepare(several_rows; want = :lp, bound = (; y, x, z), type_stability = :error)
    @test kept(f, y, x, z) == [log.(y)]
    before = f(0.7)
    @test before ≈ 0.7 * sum(log.(y))
    for v in (x, z, y)
        push!(v, 3.5)
        @test thrown(f, 0.7) == DimensionMismatch("different lengths")
        pop!(v)
    end
    for n in (4, 2)
        foreach(v -> resize!(v, n), (y, x, z))
        err = thrown(f, 0.7)
        @test err isa DimensionMismatch && occursin("when the data was bound", err.msg)
    end
    foreach(v -> push!(v, 2.5), (y, x, z))
    @test f(0.7) === before
end

@testset "data that the term refuses, and new data after it" begin
    cache = PreparationCache()
    good, bad = [0.5, 1.5], [0.5, -1.5]
    first_kernel = prepare!(cache, by_loop; want = :lp, bound = (; y = good))
    refused = prepare!(cache, by_loop; want = :lp, bound = (; y = bad))
    @test thrown(refused, 0.3, 1.2) == (DomainError, -1.5)
    again = prepare!(cache, by_loop; want = :lp, bound = (; y = [2.5, 3.5]))
    @test again(0.3, 1.2) ≈ plain([2.5, 3.5], 0.3, 1.2) rtol = 1e-15
    @test first_kernel(0.3, 1.2) ≈ plain(good, 0.3, 1.2) rtol = 1e-15
    @test thrown(refused, 0.3, 1.2) == (DomainError, -1.5)
end

@kernel two_terms(y::V, z::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += m * log(y[i]) + m^2 * sqrt(z[i])
        end
        t
    end
end
@testset "bound data whose length the caller changed" begin
    y = [0.5, 1.5, 2.5]
    f = prepare(by_loop; want = :lp, bound = (; y))
    g = prepare(two_terms; want = :lp, bound = (; y, z = [1.0, 2.0, 3.0]))
    before = f(0.3, 1.2)
    append!(y, fill(2.0, 20_000))
    @test_throws DimensionMismatch f(0.3, 1.2)
    @test_throws DimensionMismatch g(0.7)
    resize!(y, 2)
    @test_throws DimensionMismatch f(0.3, 1.2)
    resize!(y, 3)[3] = 2.5
    @test f(0.3, 1.2) === before
    # A range that starts at 1 and has the right length, but steps over the end.
    @test_throws DimensionMismatch ReactiveKernels._loop_rows(1:2:3, ones(2))
    @test ReactiveKernels._loop_rows(1:2, ones(2), ones(2)) === 1:2
end
@testset "two different terms that throw, in turn" begin
    plain_two(y, z, m) = (t = 0.0; for i in eachindex(y); t += m * log(y[i]) + m^2 * sqrt(z[i]); end; t)
    cache = PreparationCache(); y, z = [1.5, 2.5], [0.5, 4.0]
    bind(y, z) = prepare!(cache, two_terms; want = :lp, bound = (; y, z))
    old = bind(y, z)
    # Binding throws nothing. The call throws what the plain loop throws first: with both
    # arrays bad that is the square root in the first row, not the logarithm in the second.
    for (y, z) in (([1.5, -2.5], z), (y, [-0.5, 4.0]), ([1.5, -2.5], [-0.5, 4.0]), (y, [0.5]))
        f = bind(y, z)
        @test thrown(f, 0.7) == thrown(m -> plain_two(y, z, m), 0.7) != "nothing thrown"
    end
    new = bind([3.5, 0.5], [2.0, 1.0])
    @test new(0.7) ≈ plain_two([3.5, 0.5], [2.0, 1.0], 0.7) rtol = 1e-15
    @test old(0.7) ≈ plain_two(y, z, 0.7) rtol = 1e-15
    # The term that does not throw is kept also beside one that does.
    bad_y, bad_z = [1.5, -2.5], [-0.5, 4.0]
    no_log, no_root = bind(bad_y, z), bind(y, bad_z)
    @test sqrt.(z) in kept(no_log, bad_y, z) && log.(y) in kept(no_root, y, bad_z)
    # Each kernel keeps its own arrays after another binding.
    @test bind(y, z)(0.7) === old(0.7)
    @test thrown(no_log, 0.7) == (DomainError, -2.5) && thrown(no_root, 0.7) == (DomainError, -0.5)
end

@kernel number_term(y::V, c::Float64, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += m * y[i] * log(c)
        end
        t
    end
end
@testset "a term that does not read the index is one number" begin
    f = prepare(number_term; want = :lp, bound = (; y = [0.5, 1.5], c = 3.0))
    @test f(0.7) ≈ 0.7 * 2.0 * log(3.0) rtol = 1e-15
    @test !any(c -> c isa Vector && length(c) == 2 && c != [0.5, 1.5], collect(Any, f.constants))
    # A loop without a row does not compute it.
    @test prepare(number_term; want = :lp, bound = (; y = Float64[], c = -1.0))(0.7) === 0.0
    f = prepare(number_term; want = :lp, bound = (; y = [0.5], c = -1.0))
    @test thrown(f, 0.7) == (DomainError, -1.0)
end

@kernel guarded(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += y[i] > 0 ? m * log(y[i]) : m^2 * log(1 - y[i])
        end
        t
    end
end
@kernel law_like(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            yi = y[i]
            off = yi <= 0
            ly = off ? 0.0 : log(yi)
            t += off ? -Inf : -(ly - m)^2
        end
        t
    end
end
@kernel first_entries(rows::Vector{V}, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for k in 1:length(rows)
            if !isempty(rows[k])
                t += m * log(rows[k][1])
            end
        end
        t
    end
end
@testset "a term behind a condition on the data" begin
    for y in ([0.5, 1.5], [-0.5, 1.5], [-0.5, -1.5], [0.0, 2.0], Float64[])
        f = prepare(guarded; want = :lp, bound = (; y))
        @test f(0.7) ≈ sum(yi > 0 ? 0.7log(yi) : 0.49log(1 - yi) for yi in y; init = 0.0) rtol = 1e-15
    end
    @test prepare(law_like; want = :lp, bound = (; y = [0.5, 1.5]))(0.7) ≈ -(log(0.5) - 0.7)^2 - (log(1.5) - 0.7)^2 rtol = 1e-15
    @test prepare(law_like; want = :lp, bound = (; y = [0.5, -1.5]))(0.7) === -Inf
    cache = PreparationCache()
    bind(rows) = prepare!(cache, first_entries; want = :lp, bound = (; rows))
    empty_first = bind([Float64[], [2.0]])
    filled = bind([[3.0], [2.0, 5.0]])
    @test empty_first(0.7) ≈ 0.7log(2.0) rtol = 1e-15
    @test filled(0.7) ≈ 0.7 * (log(3.0) + log(2.0)) rtol = 1e-15
    bad_entry = bind([[-3.0], [2.0]])
    @test thrown(bad_entry, 0.7) == (DomainError, -3.0)
end

# The same logarithm once behind a condition on the data and once behind one on `m`.
@kernel two_places(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += y[i] > 0 && y[i] < 1 ? m * log(y[i]) : (m > 0 ? m + log(y[i]) : m)
        end
        t
    end
end
@testset "an array is read only where its conditions were asked" begin
    f = prepare(two_places; want = :lp, bound = (; y = [0.5, 0.0, 2.0]))
    @test f(0.7) === -Inf
    @test f(-0.7) ≈ -0.7log(0.5) - 1.4 rtol = 1e-15
    f = prepare(two_places; want = :lp, bound = (; y = [0.5, -2.0]))
    @test_throws DomainError f(0.7)
    @test f(-0.7) ≈ -0.7log(0.5) - 0.7 rtol = 1e-15
end

@kernel counted(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += m * counted_log(y[i]) + counted_log(y[i])
        end
        t
    end
end
@kernel cheap(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += y[i] <= 1 ? m * y[i]^2 : m + y[i]
        end
        t
    end
end
@testset "one array for a term written twice, and none for a read" begin
    y = [0.5, 1.5, 2.5]
    calls[] = 0
    f = prepare(counted; want = :lp, bound = (; y))
    at_binding = calls[]; f(0.7); f(0.8)
    @test at_binding == length(y) && calls[] == at_binding
    @test kept(f, y) == [log.(y)]
    g = prepare(cheap; want = :lp, bound = (; y))
    @test isempty(kept(g, y))
    @test g(0.7) ≈ 0.7 * 0.25 + 1.4 + 4.0 rtol = 1e-15
end

# Names that do not stand for one value of the data in a step.
@kernel moved_index(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in 1:2
            i += 1
            t += m * log(y[i])
        end
        t
    end
end
@kernel step_before(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0; before = 1.0
        for i in eachindex(y)
            t += m * exp(y[i] - before)
            before = y[i]
        end
        t
    end
end
# The loop gives an input another array, and an array of its own another name.
@kernel other_input(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in 1:3
            t += m * exp(y[i])
            y = [m, m, m]
        end
        t
    end
end
@kernel buffer_renamed(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0; v = zeros(length(y))
        for i in eachindex(y)
            t += m * exp(v[i])
            v = copy(y)
            v[i] = m
        end
        t
    end
end
@kernel assigned_twice(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            a = y[i]
            t += m * log(a)
            a = a + 1
            t += m * log(a)
        end
        t
    end
end
@kernel own_buffer(y::V, m::Float64) = begin
    lp::Float64 = begin
        buffer = copy(y)
        other = buffer
        t = 0.0
        for i in eachindex(y)
            other[i] = y[i] + m
            t += m * log(buffer[i])
        end
        t
    end
end
@kernel every_other(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in 2:2:length(y)
            t += m * log(y[i])
        end
        t
    end
end
@kernel stops_early(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            y[i] < 0 && break
            t += m * log(y[i])
        end
        t
    end
end
# `a` is assigned in an arm and read after it.
@kernel assigned_in_an_arm(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            a = m
            if y[i] > 0
                b = log(y[i])
                a = b * m
            end
            t += a
        end
        t
    end
end
@kernel read_after_the_arm(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            if y[i] > 0
                b = log(y[i])
            end
            t += y[i] > 0 ? b * m : m
        end
        t
    end
end
# As a gradient is written: the same name in two arms, and one name for two values.
@kernel same_name(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0; u = 0.0
        for i in eachindex(y)
            a = if y[i] > 1
                small = y[i] < 2
                small ? m * log(y[i]) : m * exp(-y[i])
            else
                m
            end
            b = if y[i] > 1
                small = y[i] < 2
                small ? m * log(y[i]) : m
            else
                small = y[i] < 0.75
                small ? m * sin(y[i]) : m * cos(y[i])
            end
            c = log(y[i])
            t += a * c
            c = exp(-y[i])
            u += b * c
            c = m
            u += b * exp(c)
        end
        t + u
    end
end
# An operand assigns a name that another operand reads.
@kernel in_an_operand(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            a = y[i]
            t += (a = m; a) + exp(a)
            t += round(m * log(y[i]); digits = 3) + round(log(y[i]); digits = 3)
        end
        t
    end
end
# A term whose own value is `nothing` in a row that no condition excludes.
maybe_log(v) = v > 0 ? log(v) : nothing
@kernel no_number(y::V, a::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for k in eachindex(y)
            t += something(maybe_log(y[k]), a)
        end
        t
    end
end
@kernel no_number_guarded(y::V, a::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for k in eachindex(y)
            t += y[k] < 5 ? something(maybe_log(y[k]), a) : a * maybe_log(y[k])
        end
        t
    end
end
# The loop's names are also the labels of keyword arguments.
@kernel labels(y::V, a::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for init in eachindex(y)
            t += a * labelled(y[init]; init = 2.0)
            t += a * labelled(y[init], init = 3.0)
            t += a * labelled(1.0; init)
            shift = y[init]
            t += a * labelled(1.0; init = shift, shift)
        end
        t
    end
end
# Two terms that differ only in the kind of a number.
piece(x, ::Int) = x
piece(x, ::Float64) = x + 1.0
@kernel two_kinds(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += m * piece(y[i], 1)
            t -= m * piece(y[i], 1.0)
        end
        t
    end
end
# A term that gives an integer in one row and a float in another.
whole(v) = v > 1 ? round(Int, v) : v
@kernel two_types(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += m / whole(y[i])
        end
        t
    end
end
labelled(v; init = 0.0, rest...) = log(v) + init + 100length(rest)
# The label of an argument that spells a live input, in an arm.
@kernel live_label(y::V, init::Float64) = begin
    lp::Float64 = if init > 0
        t = 0.0
        for k in eachindex(y)
            t += init * labelled(y[k]; init = 2.0)
        end
        t
    else
        0.0
    end
end
# A term that reads the name of another one, and one behind a condition on it.
@kernel chained(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            a = counted_log(y[i])
            t += m * a + m^2 * sin(a)
            t += a > 0 ? m * sqrt(a) : m
        end
        t
    end
end
# A name that only a term reads, and a condition in front of the loop.
counted_sum(y) = (calls[] += 1; sum(y))
@kernel in_front(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        if counted_sum(y) > 1
            for i in eachindex(y)
                a = log(y[i])
                t += m * sin(a)
            end
        end
        t
    end
end
@kernel nested_front(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        if y[2] > 0
            if counted_log(y[1]) > 0
                for i in eachindex(y)
                    t += m * cos(y[i])
                end
            end
        end
        t
    end
end
@testset "binding computes nothing twice" begin
    y = [0.5, 1.5, 2.5, 4.0]
    calls[] = 0
    f = prepare(chained; want = :lp, bound = (; y))
    @test calls[] == length(y)
    @test f(0.7) === prepare(chained; want = :lp)(y, 0.7)
    calls[] = 0
    @test f(0.7) === f(0.7) && calls[] == 0
    @test all(in(kept(f, y)), (log.(y), sin.(log.(y)), [yi > 1 ? sqrt(log(yi)) : 1.0 for yi in y]))
    # The logarithm behind a refused root is still read from its array.
    bad = [0.5, -1.0]
    calls[] = 0
    f = prepare(chained; want = :lp, bound = (; y = bad))
    @test thrown(f, 0.7) == (DomainError, -1.0)
    calls[] = 0
    f = prepare(in_front; want = :lp, bound = (; y))
    @test calls[] == 1
    @test kept(f, y) == [sin.(log.(y))]
    @test f(0.7) === f(0.7) && calls[] == 1
    @test f(0.7) === prepare(in_front; want = :lp)(y, 0.7)
    f = prepare(in_front; want = :lp, bound = (; y = [0.5, 0.25]))
    @test f(0.7) === 0.0
end
@testset "a guard shared by a loop and its tables respects the outer arm" begin
    cache = PreparationCache()
    bind(y) = prepare!(cache, nested_front; want = :lp, bound = (; y))
    calls[] = 0
    skipped = bind([-1.0, -2.0])
    @test skipped(0.7) === skipped(1.3) === 0.0 && calls[] == 0
    y = [2.5, 1.5]
    used = bind(y)
    @test calls[] == 1
    @test used(0.7) ≈ 0.7 * sum(cos, y)
    @test used(1.3) ≈ 1.3 * sum(cos, y)
    @test calls[] == 1
    refused = bind([-1.0, 2.0])
    calls[] = 0
    @test thrown(refused, 0.7) == (DomainError, -1.0)
    @test thrown(refused, 1.3) == (DomainError, -1.0)
    @test calls[] == 2
    @test skipped(0.7) === 0.0 && calls[] == 2
end
# Names that nothing reads, also not a term, in the loop and in an arm of a live condition.
@kernel unread_name(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            a = log(y[i])
            b = sqrt(a)
            t += m * y[i]
        end
        t
    end
end
@kernel unread_in_an_arm(y::V, m::Float64) = begin
    lp::Float64 = if m > 0
        t = 0.0
        for i in eachindex(y)
            a = log(y[i])
            t += m * y[i]
        end
        t
    else
        m
    end
end
@testset "a statement that nothing reads still throws, cache $cached" for cached in (false, true)
    bind(kernel, y) = prepare(kernel; want = :lp, bound = (; y),
        (cached ? (; _data_cache = ReactiveKernels._DataValues(getfield(kernel, :graph))) : (;))...)
    for y in ([-1.0], [2.0, -1.0], [2.0, 0.5], [2.0, 3.0]), kernel in (unread_name, unread_in_an_arm), m in (0.7, -0.7)
        f, free = bind(kernel, y), prepare(kernel; want = :lp)
        want = thrown(m -> free(y, m), m)
        @test thrown(f, m) == want && (want != "nothing thrown" || f(m) === free(y, m))
    end
    f = bind(unread_name, [-1.0])
    @test thrown(f, 0.7) == (DomainError, -1.0)
end
# A live step owns `v`, and a bound step that is needed for `w` gives a `v` too.
live_pair(x) = (x + 1.0, [x, x - 1.0])
bound_pair(d) = (d .+ 10.0, sum(d))
@kernel two_owners(x::Float64, d::V, m::Float64) = begin
    (u::Float64, v::V) = live_pair(x)
    @recipe (v, w::Float64) = bound_pair(d)
    lp::Float64 = if m > 0
        t = 0.0
        for i in eachindex(v)
            t += m * log(v[i])
        end
        t
    else
        m
    end
end
@testset "a value that a live step owns is no data" begin
    d = [0.5, 1.5]
    f = prepare(two_owners; want = (:u, :w, :lp), bound = (; d))
    free = prepare(two_owners; want = (:u, :w, :lp))
    @test f(3.0, 0.7) === free(3.0, d, 0.7) === (4.0, 2.0, 0.7log(3.0) + 0.7log(2.0))
    @test f(-3.0, -0.7) === (-2.0, 2.0, -0.7)
    @test thrown(f, -3.0, 0.7) == (DomainError, -3.0)
    @test !occursin("loop_term", string(code_expr(f)))
end
# A part that does not read the index: beside a live value, inside a larger term, and below
# a condition on the index.
positive_sum(y) = (calls[] += 1; sum(y) > 0 ? sum(y) : throw(DomainError(sum(y))))
const SHARED = Dict{Symbol,Any}()
for (name, body) in (
        :left => :(t += m * y[i] / counted_sum(y)),
        :inside => :(t += m * (y[i] / counted_sum(y))),
        :below => :(t += y[i] > 0 ? m * y[i] / counted_sum(y) : m),
        :inside_below => :(t += y[i] > 0 ? m * log(y[i] / counted_sum(y)) : m),
        :named => :(s = counted_sum(y); t += m * log(abs(y[i]) + abs(s))),
        :refuses => :(t += y[i] > 0 ? m * sqrt(y[i] / positive_sum(y)) : m))
    SHARED[name] = @eval @kernel $(Symbol(:shared_, name))(y::V, m::Float64) = begin
        lp::Float64 = begin
            t = 0.0
            for i in eachindex(y)
                $body
            end
            t
        end
    end
end
@testset "a part that does not read the index is computed once: $name" for name in sort!(collect(keys(SHARED)))
    kernel = SHARED[name]
    free = prepare(kernel; want = :lp)
    for y in ([0.5, 1.5, 2.5], [-0.5, 1.5, 2.5], [1.0, -0.25, 0.5, -0.75], [2.0, -3.0])
        want = thrown(m -> free(y, m), 0.7)
        calls[] = 0
        f = prepare(kernel; want = :lp, bound = (; y))
        at_binding = calls[]
        @test thrown(f, 0.7) == want
        # Data that a term refuses are bound again without it, so there it can be more.
        want == "nothing thrown" || continue
        @test at_binding == 1
        calls[] = 0
        @test f(0.7) === free(y, 0.7) && calls[] == count(name in (:below, :inside_below, :refuses) ? >(0) : Returns(true), y)
    end
    # No row, and no row that gets there: nothing throws. Below a condition on the index
    # nothing is computed either.
    below = name in (:below, :inside_below, :refuses)
    for y in (below ? (Float64[], [-1.0, -2.0]) : (Float64[],))
        calls[] = 0
        f = prepare(kernel; want = :lp, bound = (; y))
        @test f(0.7) === (isempty(y) ? 0.0 : 0.7 + 0.7) && calls[] == (below ? 0 : 1)
    end
end
# A name that a later statement replaces: what reads the new value does not depend on the old
# one, unless the statement or a condition above it does.
counted_total(y, c) = (calls[] += 1; sum(y) + c)
const REPLACED = Dict{Symbol,Any}()
for (name, body) in (
        :replaced => :(c = y[i]; t += m * c; c = 2.0; t += m * counted_total(y, c)),
        :raised => :(c = y[i]; c = c + 1; t += m * counted_total(y, c)),
        :below => :(c = y[i]; if c > 1; c = 2.0; t += m * counted_total(y, c); end),
        :throws => :(c = log(y[i]); t += m * c; c = 2.0; t += m * counted_total(y, c)))
    REPLACED[name] = @eval @kernel $(Symbol(:replaced_, name))(y::V, m::Float64) = begin
        lp::Float64 = begin
            t = 0.0
            for i in eachindex(y)
                $body
            end
            t
        end
    end
end
@testset "a name that a later statement replaces: $name" for (name, rows) in (:replaced => 1, :raised => 4, :below => 1, :throws => 1)
    y = [0.5, 1.5, 2.5, 4.0]
    calls[] = 0
    f = prepare(REPLACED[name]; want = :lp, bound = (; y))
    @test calls[] == rows                          # 4 where the value differs by row
    calls[] = 0
    @test f(0.7) === f(0.7) && calls[] == 0
    @test f(0.7) === prepare(REPLACED[name]; want = :lp)(y, 0.7)
end
@testset "the first statement of a replaced name still throws" begin
    f = prepare(REPLACED[:throws]; want = :lp, bound = (; y = [0.5, -1.5]))
    @test thrown(f, 0.7) == (DomainError, -1.5)
end
# A pair is no number, so its parts move. An array is read again below a condition.
@kernel pair_of_logs(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            a = (counted_log(y[i]), sin(y[i]))
            t += m * a[1] + a[2]
        end
        t
    end
end
@kernel read_below(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += m * counted_log(y[i])
            if y[i] > 1
                t += m^2 * counted_log(y[i])
            end
        end
        t
    end
end
@testset "parts of a term that stays, and one array for two places" begin
    y = [0.5, 1.5, 2.5]
    for kernel in (pair_of_logs, read_below)
        calls[] = 0
        f = prepare(kernel; want = :lp, bound = (; y))
        @test calls[] == length(y)
        @test f(0.7) === f(0.7) && calls[] == length(y)
        @test f(0.7) === prepare(kernel; want = :lp)(y, 0.7)
    end
    bad = [0.5, -1.5]
    f = prepare(read_below; want = :lp, bound = (; y = bad))
    @test thrown(f, 0.7) == (DomainError, -1.5)
end
@testset "the label of an argument is no read" begin
    f = prepare(live_label; want = :lp, bound = (; y = [-1.0]))
    @test f(-1.0) === 0.0
    @test thrown(f, 1.0) == (DomainError, -1.0)
    y = [0.5, 2.0]
    f = prepare(live_label; want = :lp, bound = (; y))
    @test kept(f, y) == [log.(y) .+ 2.0]
    @test !occursin("labelled(", string(code_expr(f)))
    @test isequal(f(0.7), prepare(live_label; want = :lp)(y, 0.7))
end
@testset "terms are told apart by the kind of their numbers" begin
    y = [2.0]
    f = prepare(two_kinds; want = :lp, bound = (; y))
    @test f(3.0) === -3.0
    @test sort(kept(f, y); by = only) == [[2.0], [3.0]]
    y = [0.5, 3.2]
    f = prepare(two_types; want = :lp, bound = (; y))
    @test isempty(kept(f, y))
    @test isequal(f(0.7), prepare(two_types; want = :lp)(y, 0.7))
end
# Arrays that a step of the loop makes and writes into, under one name, under two, and
# through an array of arrays.
@kernel written_in_loop(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            v = fill(y[i], 1)
            v[1] = m
            t += m * exp(v[1])
        end
        t
    end
end
@kernel written_by_call(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            v = fill(y[i], 2)
            w = v
            fill!(v, m)
            t += m * exp(w[1]) + exp(y[i])
        end
        t
    end
end
@kernel written_other_name(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            v = fill(y[i], 2)
            w = v
            w .= m
            t += m * exp(v[1])
        end
        t
    end
end
@kernel written_inside(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            v = copy(y)
            r = fill(v, 1)
            r[1] .= m
            t += m * exp(v[1])
        end
        t
    end
end
@kernel written_inside_by_call(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            v = copy(y)
            r = fill(v, 1)
            fill!(r[1], m)
            t += m * exp(v[1])
        end
        t
    end
end
# `map!` writes into `out`, and the function passed to it into `v`.
filled!(v) = (fill!(v, 1.0); 2.0)
@kernel written_by_passed(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            v = copy(y)
            out = zeros(1)
            map!(filled!, out, fill(v, 1))
            t += m * exp(v[1]) + out[1]
        end
        t
    end
end
@testset "an array that the loop writes into is no data" begin
    y = [0.0]; m = 1.0
    for kernel in (written_in_loop, written_other_name, written_inside, written_inside_by_call)
        f = prepare(kernel; want = :lp, bound = (; y))
        @test f(m) === prepare(kernel; want = :lp)(y, m) === exp(1.0)
        @test f(2.0) === 2exp(2.0)
        @test isempty(kept(f, y))
        @test y == [0.0]
    end
    y = [0.5, 1.5]
    @test prepare(written_by_passed; want = :lp, bound = (; y))(0.7) ≈ 2 * (0.7 * exp(1.0) + 2.0) rtol = 1e-15
    f = prepare(written_by_call; want = :lp, bound = (; y))
    @test isequal(f(0.7), prepare(written_by_call; want = :lp)(y, 0.7))
    @test kept(f, y) == [exp.(y)]                  # the term beside the writes still moves
end
@testset "a term that is nothing in a row, and labels of arguments" begin
    y = [0.0, 1.0]
    f = prepare(no_number; want = :lp, bound = (; y))
    @test f(3.0) === 3.0 && f(5.0) === 5.0
    @test isempty(kept(f, y))
    y = [0.0, 1.0, 7.0, 0.0]
    f = prepare(no_number_guarded; want = :lp, bound = (; y))
    @test f(3.0) === prepare(no_number_guarded; want = :lp)(y, 3.0) === 6.0 + 3log(7.0)
    y = [0.5, 2.0]
    f = prepare(labels; want = :lp, bound = (; y))
    @test isequal(f(0.7), prepare(labels; want = :lp)(y, 0.7))
    @test f(1.0) ≈ 2sum(log, y) + 2 * 5.0 + 3.0 + sum(y) + 200 rtol = 1e-15
    @test !occursin("labelled(", string(code_expr(f)))
end
@testset "a name stands for its last assignment" begin
    y = [0.5, 0.8, 1.5, 2.5]; m = 0.7
    f = prepare(same_name; want = :lp, bound = (; y))
    @test isequal(f(m), prepare(same_name; want = :lp)(y, m))
    @test count(r"\b(log|sin|cos)\(", string(code_expr(f))) == 0
    @test count(r"exp\(", string(code_expr(f))) == 1      # that of the parameter
    f = prepare(in_an_operand; want = :lp, bound = (; y))
    @test isequal(f(m), prepare(in_an_operand; want = :lp)(y, m))
    @test count(r"\bround\(", string(code_expr(f))) == 1
end
@testset "a name assigned in an arm" begin
    y = [0.5, -1.5, 2.5]; m = 0.7
    @test prepare(assigned_in_an_arm; want = :lp, bound = (; y))(m) ≈ m * (log(0.5) + 1 + log(2.5)) rtol = 1e-15
    @test prepare(read_after_the_arm; want = :lp, bound = (; y))(m) ≈ m * (log(0.5) + 1 + log(2.5)) rtol = 1e-15
end
@testset "what does not stand for one value of the data in a step" begin
    y = [0.5, 1.5, 2.5, 4.0]; m = 0.7
    @test prepare(moved_index; want = :lp, bound = (; y))(m) ≈ m * (log(1.5) + log(2.5)) rtol = 1e-15
    @test prepare(step_before; want = :lp, bound = (; y))(m) ≈ m * (exp(-0.5) + exp(1.0) + exp(1.0) + exp(1.5)) rtol = 1e-15
    @test prepare(other_input; want = :lp, bound = (; y))(m) ≈ m * (exp(0.5) + 2exp(m)) rtol = 1e-15
    @test prepare(buffer_renamed; want = :lp, bound = (; y))(m) ≈ m * (1 + exp(1.5) + exp(2.5) + exp(4.0)) rtol = 1e-15
    @test prepare(assigned_twice; want = :lp, bound = (; y))(m) ≈ m * sum(log.(y) .+ log.(y .+ 1)) rtol = 1e-15
    @test prepare(own_buffer; want = :lp, bound = (; y))(m) ≈ m * sum(log.(y .+ m)) rtol = 1e-15
    @test y == [0.5, 1.5, 2.5, 4.0]
    @test prepare(every_other; want = :lp, bound = (; y))(m) ≈ m * (log(1.5) + log(4.0)) rtol = 1e-15
    @test prepare(stops_early; want = :lp, bound = (; y = [0.5, -1.5, 2.5]))(m) ≈ m * log(0.5) rtol = 1e-15
end

@kernel in_an_arm(y::V, m::Float64) = begin
    lp::Float64 = if m > 0
        t = 0.0
        for i in eachindex(y)
            t += m * log(y[i])
        end
        t
    else
        u = 0.0
        for i in eachindex(y)
            u += m * log(y[i]) - 1
        end
        u
    end
end
@kernel in_one_arm(y::V, m::Float64) = begin
    lp::Float64 = if m > 0
        t = 0.0
        for i in eachindex(y)
            t += m * log(y[i])
        end
        t
    else
        m
    end
end
@testset "a loop in the arm of a condition on a parameter" begin
    y = [0.5, 1.5, 2.5]
    f = prepare(in_an_arm; want = :lp, bound = (; y))
    @test f(0.7) ≈ 0.7 * sum(log, y) rtol = 1e-15
    @test f(-0.7) ≈ -0.7 * sum(log, y) - 3 rtol = 1e-15
    @test kept(f, y) == [log.(y)]      # both loops read one array
    # The arm that is not taken computes nothing and throws nothing.
    g = prepare(in_one_arm; want = :lp, bound = (; y = [0.5, -1.5]))
    @test g(-0.7) === -0.7
    @test_throws DomainError g(0.7)
end

@kernel mixed_kinds(y::V, m::Float64) = begin
    lp::Float64 = begin
        t = 0.0
        for i in eachindex(y)
            t += m * sum(filter(>(y[i]), y); init = 0.0) + m * length(string(y[i]))
        end
        t
    end
end
const COMPARED = (; guarded, law_like, two_places, counted, cheap, moved_index, step_before, other_input,
    buffer_renamed, assigned_twice, own_buffer, every_other, stops_early,
    assigned_in_an_arm, read_after_the_arm, in_an_arm, in_one_arm, mixed_kinds,
    same_name, in_an_operand, no_number, labels, two_kinds, two_types,
    written_in_loop, written_by_call, written_other_name, written_inside, written_inside_by_call)
@testset "bound and unbound data give the same bits" begin
    numbers = 0
    for y in ([0.5, 1.5, 2.5, 4.0], [3.0, 0.1, 1e-300, 7.25, 1e300], [1.0, 1.0, 1.0]), m in (0.7, -1.3, 1e-9)
        for kernel in COMPARED
            free, bound = prepare(kernel; want = :lp), prepare(kernel; want = :lp, bound = (; y))
            error = thrown(m -> free(y, m), m)
            @test thrown(bound, m) == error
            error == "nothing thrown" || continue
            @test isequal(free(y, m), bound(m))
            numbers += 1
        end
        @test isequal(prepare(by_loop; want = :lp)(y, m, 1.2), prepare(by_loop; want = :lp, bound = (; y))(m, 1.2))
        @test isequal(prepare(two_terms; want = :lp)(y, 2y, m), prepare(two_terms; want = :lp, bound = (; y, z = 2y))(m))
        @test isequal(prepare(number_term; want = :lp)(y, 2.5, m), prepare(number_term; want = :lp, bound = (; y, c = 2.5))(m))
    end
end
# Bodies beside the same body in a plain function. The step moves nothing that it cannot
# follow: names with a type, and names that hold an object which a call can write into.
setfirst(v, m) = (v[1] = m; nothing)
setref(r, m) = (r[] = m; nothing)
in_vector(a) = [a, 1.0]
const BODIES = [
    :typed_then_plain => :(for i in eachindex(y); c::Float32 = y[i]; c = y[i] * 1.1; t += m * log(c); end),
    :plain_then_typed => :(for i in eachindex(y); c = y[i] * 1.1; t += m * log(c); c::Float32 = y[i]; t += c; end),
    :typed_in_an_arm => :(for i in eachindex(y); if y[i] > 100; c::Float32 = y[i]; end; c = y[i] * 1.1; t += m * log(c); end),
    :typed_live => :(for i in eachindex(y); c::Float32 = m; t += c; c = y[i] * 1.1; t += m * log(c); end),
    :typed_once => :(for i in eachindex(y); c::Float32 = y[i] * 1.1; t += m * log(c); end),
    :typed_in_front => quote c::Float32 = 1.1; for i in eachindex(y); t += m * log(y[i] * c); end end,
    :twice => :(for i in eachindex(y); c = m; t += c; c = y[i] * 1.1; t += m * log(c); end),
    :raised => :(for i in eachindex(y); c = y[i]; c += 1; t += m * log(c); c = y[i] * 1.1; t += m * exp(c); end),
    :two_ranges => quote for i in 1:length(y)-1; t += m * log(y[i]); end; for i in 1:length(y); t += log(y[i]) / m; end end,
    :changed_in_range => quote
        c = y[1]
        for j in (c = m; 1:2)
            t += j
        end
        for i in eachindex(y)
            t += m * log(y[i] * c)
        end
    end,
    :local_function => quote g = v -> log(v) * m; for i in eachindex(y); t += g(y[i]); end end,
    :index_again => :(for i in eachindex(y); t += m * sum(log(y[i]) for i in 1:2); end),
    :written_in_front => quote v = [1.0, 2.0, 3.0]; setfirst(v, m); for i in eachindex(y); t += log(v[i] * y[i]); end end,
    :vector => :(for i in eachindex(y); v = [y[i], 1.0]; setfirst(v, m); t += log(v[1]) * y[i]; end),
    :reference => :(for i in eachindex(y); r = Ref(y[i]); setref(r, m); t += log(r[]) * y[i]; end),
    :vector_of_a_call => :(for i in eachindex(y); v = in_vector(y[i]); setfirst(v, m); t += log(v[1]) * y[i]; end),
    :other_name => :(for i in eachindex(y); v = y; t += log(v[i]) * m; end),
    :inbounds => quote @inbounds for i in eachindex(y); t += m * log(y[i]); end end,
    :simd => quote @simd for i in eachindex(y); t += m * log(y[i]); end end,
    :inbounds_read => quote for i in eachindex(y); t += m * log(@inbounds(y[i])); end end,
]
const PLAIN = Dict{Symbol,Any}(); const KERNELS = Dict{Symbol,Any}()
for (name, body) in BODIES
    PLAIN[name] = @eval (y, m) -> (t = 0.0; $body; t)
    KERNELS[name] = @eval @kernel $name(y::V, m::Float64) = begin
        lp::Float64 = begin
            t = 0.0
            $body
            t
        end
    end
end
@testset "the number of plain Julia: $name" for (name, _) in BODIES
    y = [0.5, 1.5, 2.7]
    f = prepare(KERNELS[name]; want = :lp, bound = (; y))
    @test f(1.3) === PLAIN[name](y, 1.3) === prepare(KERNELS[name]; want = :lp)(y, 1.3)
    @test y == [0.5, 1.5, 2.7]
    reads = count("_loop_read(", string(code_expr(f)))
    @test reads == get(Dict(:twice => 1, :two_ranges => 2, :raised => 0), name, 0)
end
# A program that runs once is interpreted, and each of its loops is a function of its own,
# compiled if it has many rows (`_call_once`). A program that cannot be interpreted is
# called as always. The first call of all goes that way here.
once(f, x...) = Base.invokelatest(ReactiveKernels._call_once, f, x...)
interpreted(f) = ReactiveKernels._once_program(f.ast) !== nothing
# One call: its number with its type, or its error with what it names.
function outcome(f, x...)
    try
        value = f(x...)
        (:number, typeof(value), value)
    catch err
        (:error, typeof(err), err isa DomainError ? err.val : err isa BoundsError ? err.i : nothing)
    end
end
@testset "the bits or the error of an ordinary call in `_call_once`: $name" for
        (name, kernel) in [pairs(COMPARED)...; collect(KERNELS)...; collect(SHARED)...; collect(REPLACED)...]
    for y in ([0.5, 1.5, 2.7], [0.5, -1.5, 2.7]), m in (0.7, -1.3)
        f = prepare(kernel; want = :lp, bound = (; y))
        first_call = outcome(once, f, m)
        @test isequal(first_call, outcome(f, m))
    end
end
@testset "an interpreted call, $rows rows" for rows in (0, 3, 20_000)
    y = [1.0 + mod(7i, 23) for i in 1:rows]
    f, g = prepare(by_loop; want = :lp, bound = (; y)), prepare(in_an_arm; want = :lp, bound = (; y))
    @test interpreted(f) && interpreted(g)
    for (k, x) in ((f, (0.3, 1.2)), (g, (0.7,)), (g, (-0.7,)))
        first_call = outcome(once, k, x...)
        @test first_call[2] === Float64 && isequal(first_call, outcome(k, x...))
    end
    push!(y, 2.0)
    @test thrown(once, f, 0.3, 1.2) isa DimensionMismatch
    @test thrown(once, g, 0.7) isa DimensionMismatch
end
@testset "with nothing bound, the program is the one without the split" begin
    f = prepare(by_loop; want = :lp)
    @test f([0.5, 1.5], 0.3, 1.2) ≈ plain([0.5, 1.5], 0.3, 1.2) rtol = 1e-15
    @test count("_loop_term", string(code_expr(f))) == 0
    y = [0.5, 1.5]
    @test prepare(mixed_kinds; want = :lp, bound = (; y))(0.7) ≈ 0.7 * (1.5 + 0.0) + 0.7 * 6 rtol = 1e-15
end
end
