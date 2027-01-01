module BoundArmsTest

# A branch whose outermost condition reads bound data alone: what the arm that is taken
# computes from that data is computed once, when the kernel is prepared, and nothing of an arm
# that is not taken. The values are those of the same Julia code, for all data, also when one
# kernel is prepared again for other data. One branch is a statement `c ? a : b`, another stands
# in a block.

using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Enzyme, Test

const V = Vector{Float64}
const COUNTED = Ref(0)
costly(n) = (COUNTED[] += 1; log(abs(n) + 1.0))
costly_rows(n) = (COUNTED[] += 1; [1.0 * n, 2.0 * n, 3.0 * n])
span(n) = (COUNTED[] += 1; 1:n)
steps(n) = (COUNTED[] += 1; 1:2:n)
two_numbers(n) = (COUNTED[] += 1; (1.0 * n, 2.0 * n))
along(q, s) = sum(view(q, s))
on_line(q, (a, b)) = a * q + b

# `binds`: how often a preparation calls these for each of `DATA`; `calls`: how often a call does.
const DATA = (3, -1, 0)
const CASES = NamedTuple[]
macro arm_case(name, binds, calls, live, body)
    plain, q = Symbol(name, :_plain), live.args[1]
    esc(quote
        @kernel $name($live, n::Int) = begin y = $body end
        $plain($q, n) = $body
        push!(CASES, (; name = $(QuoteNode(name)), kernel = $name, plain = $plain, binds = $binds, calls = $calls))
    end)
end
const NEVER = (0, 0, 0)

# The statement is a branch.
@arm_case ba_branch (1, 0, 1) NEVER (q::Float64) n >= 0 ? q * 2 - costly(n) : -Inf
@arm_case ba_other_arm (0, 1, 0) NEVER (q::Float64) n >= 0 ? -q : q * 2 - costly(n)
@arm_case ba_nested (1, 0, 0) NEVER (q::Float64) n >= 0 ? (n == 0 ? -q : q - costly(n)) : -Inf
@arm_case ba_live_inside (1, 0, 1) NEVER (q::Float64) n >= 0 ? (q > 100 ? -q : costly(n) * q) : -Inf
@arm_case ba_two (2, 0, 2) NEVER (q::Float64) n >= 0 ? (q + costly(n)) * (q - costly(n + 1)) : -Inf
@arm_case ba_rows (1, 0, 0) NEVER (q::V) n > 0 ? q .* costly_rows(n) : q .+ 1.0
@arm_case ba_rows_range (1, 0, 0) NEVER (q::V) n > 0 ? along(q, span(n)) : -q[1]
@arm_case ba_rows_steps (1, 0, 0) NEVER (q::V) n > 0 ? along(q, steps(n)) : -q[1]
@arm_case ba_tuple (1, 0, 0) NEVER (q::Float64) n > 0 ? on_line(q, two_numbers(n)) : -q
# The statement is a branch, and its arms are several statements. Binding does their work below a
# live condition too, also for a call that does not reach it.
@arm_case ba_statements (1, 0, 1) NEVER (q::Float64) if n >= 0; r = q * 2; r - costly(n); else; -Inf; end
@arm_case ba_statements_else (0, 1, 0) NEVER (q::Float64) n >= 0 ? -q : (r = q * 2; r - costly(n))
@arm_case ba_statements_nested (1, 1, 0) NEVER (q::Float64) if n > 0; r = q * 2; s = q > 100 ? -r : r * costly(n); s + 1; elseif n < 0; r = q - costly(n); r * 2; else; q; end
@arm_case ba_statements_rows (1, 0, 0) NEVER (q::V) if n > 0; r = q .* costly_rows(n); r .+ 1.0; else; q .+ 1.0; end
@arm_case ba_statements_live (1, 1, 1) NEVER (q::Float64) if q > 0; r = q * 2; r - costly(n); else; -q; end
# It stands in a block.
@arm_case bl_arm (1, 0, 0) NEVER (q::Float64) let r = q; if n > 0; r = r * costly(n); end; r end
@arm_case bl_else (0, 1, 1) NEVER (q::Float64) let r = q; if n > 0; r = -r; else; r = r * costly(n); end; r end
@arm_case bl_value (1, 0, 0) NEVER (q::Float64) let r = n > 0 ? q * costly(n) : -q; r + 1 end
@arm_case bl_live_inside (1, 0, 0) NEVER (q::Float64) let r = q; if n > 0; if q > 100; r = -r; else; r = r * costly(n); end; end; r end
@arm_case bl_elseif (1, 1, 1) NEVER (q::Float64) let r = q; if n > 0; r = r * costly(n); elseif n < 0; r = r - costly(n); else; r = r + costly(n + 1); end; r end
@arm_case bl_elseif_live (1, 1, 1) NEVER (q::Float64) let r = q; if n > 0; r = r * costly(n); elseif q > 100; r = -r; else; r = r - costly(n); end; r end
@arm_case bl_loop (1, 0, 0) NEVER (q::Float64) let r = q; if n > 0; for i in 1:3; r = r * costly(n) + i; end; end; r end
@arm_case bl_in_loop (1, 0, 0) NEVER (q::Float64) let r = q; for i in 1:3; if n > 0; r = r * costly(n) + i; end; end; r end
# One expression in two places. A place reads the value of another one only where that one is
# taken whenever it is.
@arm_case bl_both_arms (1, 1, 1) NEVER (q::Float64) let r = q; if n > 1; r = q * costly(n); else; r = q - costly(n); end; r end
@arm_case bl_both_other (1, 1, 1) NEVER (q::Float64) let r = q; if n <= 1; r = q - costly(n); else; r = q * costly(n); end; r end
@arm_case bl_then_after (2, 1, 1) NEVER (q::Float64) let r = q; if n > 1; r = q * costly(n); end; r - costly(n) end
@arm_case bl_before (1, 1, 1) NEVER (q::Float64) let r = q - costly(n); if n > 1; r = r * costly(n); end; r end
@arm_case bl_deeper (1, 0, 0) NEVER (q::Float64) let r = q; if n > 0; r = r * costly(n); if n > 2; r = r + costly(n); end; end; r end
@arm_case bl_deeper_first (2, 0, 0) NEVER (q::Float64) let r = q; if n > 0; if n > 2; r = r + costly(n); end; r = r * costly(n); end; r end
# The condition reads names of the block, and takes other forms than a call.
@arm_case bl_name (1, 0, 0) NEVER (q::Float64) let r = q, m = n - 1; if m > 0; r = r * costly(m); end; r end
@arm_case bl_flag (1, 0, 0) NEVER (q::Float64) let r = q, on = n > 0; if on; r = r * costly(n); end; r end
@arm_case bl_name_again (0, 0, 0) NEVER (q::Float64) let r = q, m = n; if m > 0; m = n - 10; if m > 0; r = r * costly(n); end; end; r + m end
@arm_case bl_chained (1, 0, 0) NEVER (q::Float64) let r = q; if 0 < n < 5; r = r * costly(n); end; r end
@arm_case bl_and (1, 0, 0) NEVER (q::Float64) let r = q; if n > 0 && n != 4; r = r * costly(n); end; r end
@arm_case bl_or (1, 1, 0) NEVER (q::Float64) let r = q; if n < 0 || n > 2; r = r * costly(n); end; r end
@arm_case bl_not (0, 1, 1) NEVER (q::Float64) let r = q; if !(n > 0); r = r * costly(n); end; r end
# The condition is one part as a whole, so the arm that reads the same call has it computed again.
@arm_case bl_part_above (2, 1, 1) NEVER (q::Float64) let r = q; if costly(n) > 1; r = r * costly(n); end; r end
# These stay in their arm: a live value in the condition, a name with a value that is no data, a
# call for its effect alone.
@arm_case bl_mixed NEVER (1, 0, 0) (q::Float64) let r = q; if n > 0 && q > 0; r = r * costly(n); end; r end
@arm_case bl_no_data NEVER (1, 0, 0) (q::Float64) let r = q, m = n; if m > 0; m = 7; r = r * costly(m); end; r + m end
@arm_case bl_effect NEVER (1, 0, 0) (q::Float64) let r = q; if n > 0; costly(n); end; r end
# Arrays. One that the block writes into or gives back stays in its arm.
@arm_case bl_rows (1, 0, 0) NEVER (q::V) let r = q; if n > 0; r = q .* costly_rows(n); end; r .+ 1.0 end
@arm_case bl_rows_name (1, 0, 0) NEVER (q::V) let r = q; if n > 0; a = costly_rows(n); r = q .* a .+ sum(a); end; r .+ 1.0 end
@arm_case bl_rows_range (1, 0, 0) NEVER (q::V) let r = -q[1]; if n > 0; r = along(q, span(n)); end; r end
@arm_case bl_rows_steps (1, 0, 0) NEVER (q::V) let r = -q[1]; if n > 0; r = along(q, steps(n)); end; r end
@arm_case bl_tuple (1, 0, 0) NEVER (q::Float64) let r = -q; if n > 0; r = on_line(q, two_numbers(n)); end; r end
@arm_case bl_written NEVER (1, 0, 0) (q::V) let a = zeros(3); if n > 0; a = costly_rows(n); end; a[1] += q[1]; a .* 2.0 end
@arm_case bl_given NEVER (1, 0, 0) (q::V) let r = q; if n > 0; costly_rows(n); else; r .+ 1.0; end end

live(case) = occursin("rows", String(case.name)) || case.name in (:bl_written, :bl_given) ?
    ([1.0, 2.0, 3.0], [-1.0, 0.5, 200.0]) : (1.3, 150.0)

@testset "values and counts: $(case.name)" for case in CASES
    for prepared in (prepare, prepare_nonallocating), (n, binds, calls) in zip(DATA, case.binds, case.calls)
        COUNTED[] = 0
        kernel = prepared(case.kernel; bound = (; n))
        @test COUNTED[] == binds
        for q in live(case)
            COUNTED[] = 0
            value = copy(kernel(copy(q)))
            @test COUNTED[] == calls
            @test value == case.plain(q, n)
        end
    end
end

@testset "other data: $(case.name)" for case in CASES
    cache = PreparationCache()
    for n in (3, -1, 3, 0, -1, 3)
        kernel = prepare!(cache, case.kernel; bound = (; n))
        for k in (kernel, prepare_nonallocating(kernel)), q in live(case)
            @test k(q) == case.plain(q, n)
        end
    end
end

@testset "one program for all data" begin
    for kernel in (ba_nested, bl_arm, bl_both_arms)
        cache = PreparationCache()
        taken, other = (prepare!(cache, kernel; bound = (; n)) for n in (3, -1))
        @test taken.f === other.f
    end
end

# What stands for a value of an arm that is not taken is the same in every process, since an
# exported program holds it as a constant, and it can be shown.
@testset "what stands for a range or a tuple" begin
    for (kernel, value) in ((ba_rows_range, 0:0), (bl_rows_range, 0:0), (ba_rows_steps, 0:1:0), (bl_rows_steps, 0:1:0),
            (ba_tuple, (0.0, 0.0)), (bl_tuple, (0.0, 0.0)))
        bound = prepare(kernel; bound = (; n = -1))
        @test any(x -> x === value, bound.constants)
        @test !isempty(sprint(show, MIME"text/plain"(), bound.plan))
        @test any(r -> occursin(summary(value), repr(r.op)), bound.plan.recipes)
    end
end

# An arm hands a stored array to a function that gives it back, or the arm gives a view of it.
picked(a, b) = length(b) > 2 ? a : b
@kernel ba_picked(q::V, n::Int) = begin y = n > 0 ? picked(costly_rows(n), q) : q .+ 1.0 end
@kernel bl_picked(q::V, n::Int) = begin y = let r = q .+ 1.0; if n > 0; r = picked(costly_rows(n), q); end; r end end
@kernel ba_viewed(q::V, n::Int, k::Int) = begin y = n > 0 ? view(costly_rows(n), 1:k) : view(q .+ 1.0, 1:k) end
@testset "what a call gives is the caller's" begin
    for (kernel, k) in ((ba_rows, ()), (bl_rows, ()), (bl_given, ()), (ba_picked, ()), (bl_picked, ()), (ba_viewed, (2,))), n in (3, -1)
        prepared, q = prepare(kernel; bound = (; n)), [1.0, 2.0, 3.0]
        before = copy(prepared(q, k...))
        prepared(q, k...) .= NaN
        @test prepared(q, k...) == before
        @test q == [1.0, 2.0, 3.0]
    end
end

# A function writes into the array that the arm hands it.
scaled!(a, s) = (a .*= s; a)
@kernel ba_writes(q::V, n::Int) = begin y = n > 0 ? scaled!(costly_rows(n), q[1]) : q .+ 1.0 end
@kernel bl_writes(q::V, n::Int) = begin y = let r = q .+ 1.0; if n > 0; r = scaled!(costly_rows(n), q[1]); end; r end end
@testset "a function that writes, $(prepared)" for prepared in (prepare, prepare_nonallocating)
    for kernel in (ba_writes, bl_writes), (n, value) in ((3, [6.0, 12.0, 18.0]), (-1, [3.0, 2.0, 4.0]))
        bound = prepared(kernel; bound = (; n))
        @test copy(bound([2.0, 1.0, 3.0])) == value
        @test copy(bound([2.0, 1.0, 3.0])) == value
    end
end

# Two results, as a value and its slope: in a block, and as `gradient_kernel` writes them.
@kernel bl_results(q::Float64, n::Int) = begin
    (value, slope) = let on = n >= 0
        if on
            (v, s) = n == 0 ? (-q, -1.0) : (n * log(q) - q - costly(n), n / q - 1)
            (v, s)
        else
            (-Inf, 0.0)
        end
    end
end
@kernel ba_results(q::Float64, n::Int) = begin
    on = n >= 0
    (value, slope) = if on
        none = n == 0
        (v, s) = if none
            a = -q
            (a, -1.0)
        else
            b = n * log(q) - q
            c = b - costly(n)
            (c, n / q - 1)
        end
        (v, s)
    else
        (-Inf, 0.0)
    end
end
results(q, n) = n == 0 ? (-q, -1.0) : n > 0 ? (n * log(q) - q - costly(n), n / q - 1) : (-Inf, 0.0)
@testset "two results, $(prepared)" for prepared in (prepare, prepare_nonallocating)
    want = (:value, :slope)
    for kernel in (bl_results, ba_results)
        for (n, binds) in zip(DATA, (1, 0, 0))
            COUNTED[] = 0
            bound = prepared(kernel; want, bound = (; n))
            @test COUNTED[] == binds
            COUNTED[] = 0
            @test bound(1.3) == bound(1.3)
            @test COUNTED[] == 0
            @test bound(1.3) == results(1.3, n)
        end
        # One preparation after another for data that takes another arm.
        cache = PreparationCache()
        for n in (3, -1, 0, 3, -1)
            @test prepare!(cache, kernel; want, bound = (; n))(1.3) == results(1.3, n)
        end
    end
end

# Ordinary reverse differentiation goes through the arm that is taken.
@testset "slopes, $(name)" for (name, kernel, slopes) in (("branch", ba_nested, (1.0, 0.0, -1.0)),
        ("block", bl_arm, (log(4.0), 1.0, 1.0)), ("both arms", bl_both_arms, (log(4.0), 1.0, 1.0)))
    for (n, slope) in zip(DATA, slopes)
        bound = prepare(kernel; bound = (; n))
        ad = prepare_ad(bound, AutoEnzyme(; mode = Enzyme.Reverse), 1.3; active = :q)
        value, got = ad_value_and_gradient(ad, 1.3)
        @test value == bound(1.3)
        @test got ≈ slope rtol = 1e-14
    end
end

# A computation that throws does so at the call that gets there, as the same Julia code.
failing(n) = (COUNTED[] += 1; n > 2 ? error("too large") : 1.0 * n)
undecided(n) = n > 2 ? error("no answer") : n > 0
@kernel ba_fails(q::Float64, n::Int) = begin y = n >= 0 ? q - failing(n) : -Inf end
@kernel bl_fails(q::Float64, n::Int) = begin y = let r = q; if n >= 0; r = r - failing(n); else; r = -Inf; end; r end end
@kernel ba_fails_results(q::Float64, n::Int) = begin (y, slope) = if n >= 0; r = q - failing(n); (r, 1.0); else; (-Inf, 0.0); end end
@kernel ba_would_fail(q::Float64, n::Int) = begin y = n < 0 ? q - failing(-3n) : q end
@kernel bl_would_fail(q::Float64, n::Int) = begin y = let r = q; if n < 0; r = r - failing(-3n); end; r end end
@kernel ba_fails_deeper(q::Float64, n::Int) = begin y = n > 0 ? (q > 100 ? failing(n) : q) : -q end
@kernel bl_fails_deeper(q::Float64, n::Int) = begin y = let r = -q; if n > 0; if q > 100; r = failing(n); else; r = q; end; end; r end end
@kernel ba_undecided(q::Float64, n::Int) = begin y = undecided(n) ? q - costly(n) : q end
@kernel bl_undecided(q::Float64, n::Int) = begin y = let r = q; if undecided(n); r = r - costly(n); end; r end end
@kernel ba_undecided_statements(q::Float64, n::Int) = begin y = if undecided(n); r = q; r - costly(n); else; r = q; r; end end
# One that throws below another condition on bound data.
@kernel ba_undecided_deeper(q::Float64, n::Int) = begin y = n > 0 ? (q > 100 ? (undecided(n) ? q - costly(n) : -q) : q) : -q end
@kernel bl_undecided_deeper(q::Float64, n::Int) = begin y = let r = -q; if n > 0; if q > 100; if undecided(n); r = q - costly(n); end; else; r = q; end; end; r end end
@kernel ba_undecided_below(q::Float64, n::Int) = begin y = n > 0 ? (undecided(n) ? q - costly(n) : -q) : -q end
@kernel ba_undecided_below_statements(q::Float64, n::Int) = begin y = if n > 0; r = undecided(n) ? q - costly(n) : -q; r; else; -q; end end
@kernel bl_undecided_below(q::Float64, n::Int) = begin y = let r = -q; if n > 0; if undecided(n); r = q - costly(n); end; end; r end end
# No value stands for one of this type in an arm that is not taken: it stays there.
struct Opaque
    x::V
    Opaque(x) = (COUNTED[] += 1; new([x]))
end
opened(a::Opaque, q) = a.x[1] * q
@kernel ba_opaque(q::Float64, n::Int) = begin y = n > 0 ? opened(Opaque(Float64(n)), q) : -q end
@kernel bl_opaque(q::Float64, n::Int) = begin y = let r = -q; if n > 0; r = opened(Opaque(Float64(n)), q); end; r end end
@testset "errors, $(prepared)" for prepared in (prepare, prepare_nonallocating)
    for kernel in (ba_fails, bl_fails)
        failed = prepared(kernel; bound = (; n = 3))
        @test_throws "too large" failed(1.3)
        @test_throws "too large" failed(1.3)
        @test prepared(kernel; bound = (; n = -1))(1.3) == -Inf
        @test prepared(kernel; bound = (; n = 2))(1.3) == 1.3 - 2.0
    end
    let want = (:y, :slope), failed = prepared(ba_fails_results; want, bound = (; n = 3))
        @test_throws "too large" failed(1.3)
        @test_throws "too large" failed(1.3)
        @test prepared(ba_fails_results; want, bound = (; n = -1))(1.3) == (-Inf, 0.0)
        @test prepared(ba_fails_results; want, bound = (; n = 2))(1.3) == (1.3 - 2.0, 1.0)
    end
    for kernel in (ba_would_fail, bl_would_fail)
        COUNTED[] = 0
        @test prepared(kernel; bound = (; n = 3))(1.3) == 1.3
        @test COUNTED[] == 0
        failed = prepared(kernel; bound = (; n = -1))
        @test_throws "too large" failed(1.3)
    end
    for kernel in (ba_fails_deeper, bl_fails_deeper)
        failed = prepared(kernel; bound = (; n = 3))
        @test failed(1.3) == 1.3
        @test_throws "too large" failed(150.0)
        @test prepared(kernel; bound = (; n = -1))(150.0) == -150.0
    end
    # Where the condition throws, its arm stays in the call, which asks the condition first.
    for kernel in (ba_undecided, bl_undecided, ba_undecided_statements)
        COUNTED[] = 0
        failed = prepared(kernel; bound = (; n = 3))
        @test_throws "no answer" failed(1.3)
        @test COUNTED[] == 0
        @test prepared(kernel; bound = (; n = -1))(1.3) == 1.3
        @test prepared(kernel; bound = (; n = 2))(1.3) == 1.3 - costly(2)
    end
    for kernel in (ba_undecided_deeper, bl_undecided_deeper)
        failed, taken = prepared(kernel; bound = (; n = 3)), prepared(kernel; bound = (; n = 2))
        @test failed(1.3) == taken(1.3) == 1.3
        @test_throws "no answer" failed(150.0)
        @test taken(150.0) == 150.0 - costly(2)
        @test prepared(kernel; bound = (; n = -1))(150.0) == -150.0
    end
    for kernel in (ba_undecided_below, bl_undecided_below, ba_undecided_below_statements)
        failed = prepared(kernel; bound = (; n = 3))
        @test_throws "no answer" failed(1.3)
        @test prepared(kernel; bound = (; n = 2))(1.3) == 1.3 - costly(2)
        @test prepared(kernel; bound = (; n = -1))(1.3) == -1.3
    end
    for kernel in (ba_opaque, bl_opaque)
        COUNTED[] = 0
        excluded = prepared(kernel; bound = (; n = -1))
        @test excluded(1.3) == -1.3
        @test COUNTED[] == 0
        @test prepared(kernel; bound = (; n = 3))(1.3) == 3.0 * 1.3
    end
end

# Data for which a computation stays in its arm have a program of their own beside the others.
@testset "errors and other data in turn" begin
    cases = ((ba_fails, n -> n >= 0 ? 1.3 - n : -Inf), (bl_fails, n -> n >= 0 ? 1.3 - n : -Inf),
        (ba_undecided, n -> n > 0 ? 1.3 - costly(n) : 1.3), (bl_undecided, n -> n > 0 ? 1.3 - costly(n) : 1.3))
    for (kernel, value) in cases
        cache = PreparationCache()
        for n in (2, 3, 2, -1, 3)
            bound = prepare!(cache, kernel; bound = (; n))
            for k in (bound, prepare_nonallocating(bound))
                n == 3 ? (@test_throws ErrorException k(1.3)) : (@test k(1.3) == value(n))
            end
        end
    end
    for kernel in (ba_opaque, bl_opaque)
        cache = PreparationCache()
        for n in (-1, 3, -1)
            @test prepare!(cache, kernel; bound = (; n))(1.3) == (n > 0 ? 3.0 * 1.3 : -1.3)
        end
    end
end

# How often the condition itself runs: once at a preparation, however many values it guards, and
# not in a call, which reads the answer. If it guards none, a statement asks it in the call.
const ASKED = Ref(0)
asked(n) = (ASKED[] += 1; n >= 0)
@kernel ba_asked(q::Float64, n::Int) = begin y = asked(n) ? q - costly(n) : -Inf end
@kernel ba_asked_twice(q::Float64, n::Int) = begin y = asked(n) ? (q + costly(n)) * (q - costly(n + 1)) : -Inf end
@kernel ba_asked_inside(q::Float64, n::Int) = begin y = n < 5 ? (asked(n) ? q - costly(n) : -Inf) : q end
@kernel bl_asked(q::Float64, n::Int) = begin y = let r = -Inf; if asked(n); r = (q + costly(n)) * (q - costly(n + 1)); end; r end end
@kernel ba_asked_for_none(q::Float64, n::Int) = begin y = asked(n) ? q : -q end
@testset "the condition" begin
    asks(f) = (ASKED[] = 0; f(); ASKED[])
    for n in (3, -1), (kernel, binds, calls) in ((ba_asked, 1, 0), (ba_asked_twice, 1, 0), (ba_asked_inside, 1, 0), (bl_asked, 1, 0),
            (ba_asked_for_none, 0, 1))
        for prepared in (prepare, prepare_nonallocating)
            @test asks(() -> prepared(kernel; bound = (; n))) == binds
            bound = prepared(kernel; bound = (; n))
            @test asks(() -> bound(1.3)) == calls
        end
        free = prepare(kernel)
        @test asks(() -> free(1.3, n)) == 1
    end
end

# What reads the source of a branch still finds it where preparation took values out of an arm: the
# locals that the kernel captured, here under the name of a global too, and the names that nothing
# defines. A `sum` over a range is a loop, and its branch is divided like any other. Julia alone
# compiles a source with a generator over something else; that branch stays as it is written.
const offset = (; a = [100.0, 200.0], least = 50)
@traceable function positive_square(q)
    q > 0 || throw(ArgumentError("positive number required"))
    q * q
end
@kernel counted_part(s::Float64, k::Int) = begin
    t = 2.0 * s
    z::Float64 = t > 0 ? t - costly(k) : t * costly(k)
end
function capturing()
    offset = (; a = [0.5, 1.5], least = 0)
    raise!(v) = (v .+= offset.a[1]; v)
    @kernel in_arm(q::Float64, n::Int) = begin y = n >= 0 ? q * offset.a[1] - costly(n) : -q end
    @kernel in_condition(q::Float64, n::Int) = begin y = n >= offset.least ? q - costly(n) : -q end
    @kernel in_nested(q::Float64, n::Int) = begin y = n >= 0 ? (q > offset.a[1] ? q * offset.a[2] - costly(n) : q) : -q end
    @kernel in_sequence(q::Float64, n::Int) = begin y = n >= 0 ? (let s = q * offset.a[1]; s * s - costly(n) end) : -q end
    @kernel in_block(q::Float64, n::Int) = begin y = let r = -q; if n >= 0; r = q * offset.a[1] - costly(n); end; r end end
    @kernel in_kernel(q::Float64, n::Int) = begin y = n >= 0 ? counted_part(q * offset.a[1], n) : -q end
    @kernel generator(q::Float64, n::Int) = begin y = n >= 0 ? sum(q * k * offset.a[1] for k in 1:3) - costly(n) : -q end
    @kernel kept_generator(q::Float64, n::Int) = begin y = n >= 0 ? sum(q * k * offset.a[1] for k in (1, 2, 3)) - costly(n) : -q end
    @kernel in_let_loop(q::Float64, n::Int) = begin y = n >= 0 ? (let r = q; for _ in 1:2; r += offset.a[1] * costly(n); end; r end) : -q end
    @kernel bound_generator(q::Float64, n::Int) = begin y = n >= 0 ? q - sum(costly(n) * k for k in 1:3) : -q end
    @kernel writes(q::V, n::Int) = begin y = n >= 0 ? sum(raise!(Base.copy(q))) - costly(n) : sum(q) end
    @kernel writes_bound(q::V, n::Int) = begin y = n >= 0 ? q[1] * sum(raise!(costly_rows(n))) : sum(q) end
    (; in_arm, in_condition, in_nested, in_sequence, in_block, in_kernel, generator, kept_generator, in_let_loop, bound_generator, writes, writes_bound)
end
@testset "the source of a branch, $(prepared)" for prepared in (prepare, prepare_nonallocating)
    kernels, c = capturing(), log(4.0)
    # `in_kernel`: outside a plate, an arm that calls a kernel with a computed argument is written
    # out as one operation for each statement of that kernel. Binding takes out a whole one that
    # reads bound data alone (`ba_calls_stated`). The one here reads a live value too, so its work
    # stays in the call (todo 0ff4bou).
    for (name, value, binds, calls) in ((:in_arm, 0.65 - c, 1, 0), (:in_condition, 1.3 - c, 1, 0), (:in_nested, 1.3 * 1.5 - c, 1, 0),
            (:in_sequence, 0.65 * 0.65 - c, 1, 0), (:in_block, 0.65 - c, 1, 0), (:in_kernel, 1.3 - c, 0, 1),
            (:generator, 6 * 0.65 - c, 1, 0), (:kept_generator, 6 * 0.65 - c, 0, 1),
            (:in_let_loop, 1.3 + c, 1, 0), (:bound_generator, 1.3 - 6c, 3, 0))
        kernel = getfield(kernels, name)
        COUNTED[] = 0
        taken = prepared(kernel; bound = (; n = 3))
        @test (name, COUNTED[]) == (name, binds)
        COUNTED[] = 0
        @test taken(1.3) ≈ value rtol = 1e-14
        @test (name, COUNTED[]) == (name, calls)
        @test prepared(kernel; bound = (; n = -1))(1.3) == -1.3
    end
    q = [1.0, 2.0, 3.0]
    @test prepared(kernels.writes; bound = (; n = 3))(q) ≈ 7.5 - c rtol = 1e-14
    @test q == [1.0, 2.0, 3.0]
    # The captured function writes into an array from bound data: each call starts from the same one.
    taken = prepared(kernels.writes_bound; bound = (; n = 3))
    @test taken(q) == 19.5
    @test taken(q) == 19.5
end
@testset "the captured locals of a branch" begin
    kernels = capturing()
    for name in (:in_arm, :in_condition, :in_nested, :in_sequence, :in_block, :in_kernel), n in (3, -1)
        bound = prepare(getfield(kernels, name); bound = (; n))
        branch = last(bound.plan.recipes[findall(r -> r.source isa Expr, bound.plan.recipes)])
        @test recipe_source(branch).captures.offset.a == [0.5, 1.5]
    end
end
@kernel ba_unknown(q::Float64, n::Int) = begin y = n >= 0 ? nowhere(q) - costly(n) : -q end
@kernel bl_unknown(q::Float64, n::Int) = begin y = let r = -q; if n >= 0; r = nowhere(q) - costly(n); end; r end end
@testset "an undefined name in an arm" begin
    for kernel in (ba_unknown, bl_unknown), n in (3, -1)
        @test_throws ReactiveKernels.UnboundNameError prepare(kernel; bound = (; n), unbound_names = :error)
    end
end
# A kernel that an arm calls checks its arguments in the call, also those that preparation computed.
@kernel ba_calls_half(q::Float64, n::Int) = begin y = n >= 0 ? counted_part(q, n / 2) : -q end
@kernel ba_calls_on_data(q::Float64, n::Int) = begin y = n >= 0 ? q * counted_part(n / 2, n / 2) : -q end
@kernel ba_calls_next(q, n::Int) = begin y = n >= 0 ? counted_part(q, n + 1) : -q end
@kernel ba_calls_results(q::Float64, n::Int) = begin (y, slope) = if n >= 0; r = counted_part(q, n / 2); (r, 2.0); else; (-q, -1.0); end end
@kernel ba_calls_beside(q::Float64, m::Int, n::Int) = begin y = n >= 0 ? counted_part(q, m) : (r = q * 2; r - costly(n)) end
@kernel ba_calls_above_let(q::Float64, m::Int, n::Int) = begin y = n >= 0 ? counted_part(q, m) : (let r = q * 2; r - costly(n) end) end
@kernel ba_calls_deeper(q::Float64, m::Int, n::Int) = begin y = n >= 0 ? (q > 0 ? counted_part(q, m) : q) : (let r = q * 2; r - costly(n) end) end
@kernel ba_calls_inside(q, m::Int, n::Int) = begin y = n >= 0 ? q + (q > 0 ? counted_part(q, m) : q) : (let r = q * 2; r - costly(n) end) end
@kernel stated_part(s::Float64, k::Int) = begin
    c = costly(k)
    z::Float64 = s - c
end
@kernel ba_calls_stated(q::Float64, n::Int) = begin y = n >= 0 ? stated_part(q * 0.5, n) : -q end
@kernel ba_calls_stated_half(q::Float64, n::Int) = begin y = n >= 0 ? stated_part(q * 0.5, n / 2) : -q end
# Without declared types a called kernel has no checks, so its plan does not keep a branch whole.
@kernel loose_part(s, k) = begin; t = 2.0 * s; z = t - costly(k); end
@kernel ba_calls_loose(q::Float64, n::Int) = begin y = n >= 0 ? loose_part(q, n) : (let r = q * 2; r - costly(n) end) end
@kernel ba_calls_loose_below(q::Float64, m::Int, n::Int) = begin y = n >= 0 ? (q > 0 ? loose_part(q, m) : q) : (let r = q * 2; r - costly(n) end) end
@testset "the arguments of a called kernel, $(prepared)" for prepared in (prepare, prepare_nonallocating)
    for kernel in (ba_calls_half, ba_calls_on_data)
        @test_throws MethodError prepare(kernel)(1.3, 3)
        call = prepared(kernel; bound = (; n = 3))
        @test_throws MethodError call(1.3)
        @test prepared(kernel; bound = (; n = -1))(1.3) == -1.3
    end
    let want = (:y, :slope), call = prepared(ba_calls_results; want, bound = (; n = 3))
        @test_throws MethodError prepare(ba_calls_results; want)(1.3, 3)
        @test_throws MethodError call(1.3)
        @test prepared(ba_calls_results; want, bound = (; n = -1))(1.3) == (-1.3, -1.0)
    end
    # Each arm is divided by itself: the one that calls a kernel keeps its plan, and binding does the
    # work of the other one.
    for (n, value) in ((3, 2.6 - costly(4)), (-1, 2.6 - costly(-1)))
        COUNTED[] = 0
        call = prepared(ba_calls_beside; bound = (; n))
        @test COUNTED[] == (n < 0)
        @test any(r -> r.op isa ReactiveKernels._KernelSourceOp && ReactiveKernels._plate_branch_has_graph(r.op.f), call.plan.recipes)
        @test call(1.3, 4) == value
        @test COUNTED[] == 1
    end
    # Read as a block, this branch would lose the plan of the arm that calls a kernel, also of one
    # further down. So it stays whole, and the `let` beside it does its work in the call.
    for kernel in (ba_calls_above_let, ba_calls_deeper)
        COUNTED[] = 0
        call = prepared(kernel; bound = (; n = -1))
        @test COUNTED[] == 0
        @test call(1.3, 4) == 2.6 - log(2.0)
        @test COUNTED[] == 1
        @test prepared(kernel; bound = (; n = 3))(1.3, 4) == 2.6 - costly(4)
    end
    # A statement of the called kernel that reads bound data alone runs once, at binding.
    for (n, value, counts) in ((3, 0.65 - log(4.0), (1, 0)), (-1, -1.3, (0, 0)))
        COUNTED[] = 0
        call = prepared(ba_calls_stated; bound = (; n))
        binds, COUNTED[] = COUNTED[], 0
        @test call(1.3) ≈ value rtol = 1e-14
        @test (n, binds, COUNTED[]) == (n, counts...)
    end
    # The plan of the first arm is divided, so the `let` beside it works in the call. Below a live
    # condition there is nothing to divide with a live `m`, and the branch is read as a block.
    for (kernel, live, n, value, counts) in ((ba_calls_loose, (1.3,), 3, 2.6 - log(4.0), (1, 0)), (ba_calls_loose, (1.3,), -1, 2.6 - log(2.0), (0, 1)),
            (ba_calls_loose_below, (1.3, 4), 3, 2.6 - log(5.0), (0, 1)), (ba_calls_loose_below, (1.3, 4), -1, 2.6 - log(2.0), (1, 0)))
        COUNTED[] = 0
        call = prepared(kernel; bound = (; n))
        binds, COUNTED[] = COUNTED[], 0
        @test call(live...) ≈ value rtol = 1e-14
        @test (n, binds, COUNTED[]) == (n, counts...)
    end
    half = prepared(ba_calls_stated_half; bound = (; n = 3))
    @test_throws MethodError half(1.3)
    @test prepared(ba_calls_stated_half; bound = (; n = -1))(1.3) == -1.3
    inside = prepared(ba_calls_inside; bound = (; n = 3))
    @test inside(1.3, 4) ≈ 3.9 - costly(4) rtol = 1e-14
    @test prepared(ba_calls_inside; bound = (; n = -1))(1.3, 4) == 2.6 - log(2.0)
    @test_throws MethodError prepare(ba_calls_inside)(1, 4, 3)
    @test_throws MethodError inside(1, 4)
    next = prepared(ba_calls_next; bound = (; n = 3))
    @test next(1.3) == prepare(ba_calls_next)(1.3, 3) == 2.6 - costly(4)
    @test_throws MethodError prepare(ba_calls_next)(1, 3)
    @test_throws MethodError next(1)
end
# One expression object in two places of a statement, as a program that builds its source can
# give it: each place has the value of its own arm.
const TERM, TEST = :(costly(n)), :(n > 1)
const shared_term = kernel_from_expr(:(shared_term(q::Float64, n::Int) = begin
    y = n > 0 ? q * $TERM : q - $TERM
end); mod = @__MODULE__)
const shared_condition = kernel_from_expr(:(shared_condition(q::Float64, n::Int) = begin
    y = n > 0 ? ($TEST ? q * costly(n) : -q) : ($TEST ? q : q - costly(n))
end); mod = @__MODULE__)
@testset "one expression in two places, $(prepared)" for prepared in (prepare, prepare_nonallocating)
    for kernel in (shared_term, shared_condition), n in (3, -1)
        @test prepared(kernel; bound = (; n))(1.3) == (n > 0 ? 1.3 * costly(n) : 1.3 - costly(n))
    end
end
# With `on_error = :ignore` the throws of a source are left out, also of one that is rewritten.
@kernel ba_checked(q::Float64, n::Int) = begin y = n > 0 ? positive_square(q) - costly(n) : -q end
@kernel bl_checked(q::Float64, n::Int) = begin y = let r = -q; if n > 0; r = positive_square(q) - costly(n); end; r end end
@kernel bl_checked_first(q::Float64, n::Int) = begin
    y = let c = costly(n)
        q > 0 || throw(ArgumentError("positive number required"))
        q * q - c
    end
end
@testset "throws that are left out stay out" begin
    for kernel in (ba_checked, bl_checked, bl_checked_first)
        for (bound, rest) in (((; n = 3), ()), ((;), (3,)))
            strict, lenient = prepare(kernel; bound), prepare(kernel; bound, on_error = :ignore)
            @test strict(2.0, rest...) == lenient(-2.0, rest...) == 4.0 - log(4.0)
            @test_throws "positive number required" strict(-2.0, rest...)
        end
    end
end

# A condition on bound data that also reads something else, which changes after binding. A call
# keeps to the arm that was chosen at binding, and so never reads what stands for a value of
# the other one. Here that is the range `0:0`, and `first_entries` reads without a check.
const OPEN = Ref(false)
is_open(n) = OPEN[] && n > 0
first_entries(q, s) = (t = 0.0; @inbounds for i in s; t += q[i]; end; t)
@kernel ba_switch(q::V, n::Int) = begin y = is_open(n) ? first_entries(q, span(n)) : -q[1] end
@kernel ba_switch_inside(q::V, n::Int) = begin y = n > 0 ? (is_open(n) ? first_entries(q, span(n)) : -q[1]) : 0.0 end
@kernel ba_switch_below_live(q::V, n::Int) = begin y = n > 0 ? (q[1] > 0 ? (is_open(n) ? first_entries(q, span(n)) : -q[1]) : 0.0) : 0.0 end
@kernel bl_switch(q::V, n::Int) = begin y = let r = -q[1]; if is_open(n); r = first_entries(q, span(n)); end; r end end
@kernel bl_switch_written(q::V, n::Int) = begin y = let r = -q[1]; if OPEN[] && n > 0; r = first_entries(q, span(n)); end; r end end
@kernel bl_switch_inside(q::V, n::Int) = begin y = let r = 0.0; if n > 0; r = -q[1]; if OPEN[] && n > 0; r = first_entries(q, span(n)); end; end; r end end
@testset "a condition that changes after binding, $(prepared)" for prepared in (prepare, prepare_nonallocating)
    q = [1.0, 2.0, 3.0]
    value(opened) = opened ? 6.0 : -1.0
    for kernel in (ba_switch, ba_switch_inside, ba_switch_below_live, bl_switch, bl_switch_written, bl_switch_inside), opened in (false, true)
        OPEN[] = opened
        bound = prepared(kernel; bound = (; n = 3))
        @test bound(q) == value(opened)
        OPEN[] = !opened
        COUNTED[] = 0
        @test bound(q) == value(opened)
        @test COUNTED[] == 0
        @test prepared(kernel; bound = (; n = 3))(q) == value(!opened)
    end
end
# Binding the same data again asks the condition again.
@testset "a condition that changes between bindings" begin
    q = [1.0, 2.0, 3.0]
    for kernel in (ba_switch, ba_switch_inside, ba_switch_below_live, bl_switch, bl_switch_written, bl_switch_inside)
        cache = PreparationCache()
        for opened in (false, true, false)
            OPEN[] = opened
            bound = prepare!(cache, kernel; bound = (; n = 3))
            for k in (bound, prepare_nonallocating(bound))
                @test k(q) == (opened ? 6.0 : -1.0)
            end
        end
    end
end

# A loop over bound data beside other bound work in one arm: the loop's terms and the other part
# are computed once, when the kernel is prepared, and only where the condition admits the arm. For
# the last data the loop's term would throw.
costly_log(x) = (COUNTED[] += 1; log(x))
@kernel arm_with_loop(q::Float64, y::V, n::Int) = begin
    out = begin
        r = q
        if n > 0
            for i in eachindex(y)
                r += q * costly_log(y[i])
            end
            r = r * costly(n)
        end
        r
    end
end
@testset "a loop over bound data in an arm: n = $n, y = $y" for (n, y, binds) in
        ((3, [0.5, 1.5, 2.5], 4), (-1, [0.5, 1.5, 2.5], 0), (-1, [0.5, -1.5, 2.5], 0))
    plain(q) = (r = q; if n > 0; for x in y; r += q * log(x); end; r = r * log(n + 1.0); end; r)
    for prepared in (prepare, prepare_nonallocating)
        COUNTED[] = 0
        kernel = prepared(arm_with_loop; bound = (; y, n))
        @test COUNTED[] == binds
        for q in (1.3, 150.0)
            COUNTED[] = 0
            @test kernel(q) == plain(q)
            @test COUNTED[] == 0
        end
    end
end

# The step of a scan keeps the work of its arms.
@kernel scanned(q::Float64, n::Int) = begin
    out = scan(1:3; init = q) do r, i
        s = (t = r; if n > 0; t = t * costly(n); end; t)
        (s, s + i)
    end
end
@testset "a scan" begin
    plain(q, n) = (r = q; out = Float64[]; for i in 1:3; n > 0 && (r = r * costly(n)); push!(out, r + i); end; out)
    for n in DATA
        COUNTED[] = 0
        kernel = prepare(scanned; bound = (; n))
        @test COUNTED[] == 0
        @test kernel(1.3) == plain(1.3, n)
    end
end

end
