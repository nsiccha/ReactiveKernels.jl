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
# A condition with a part of its own, which the arm reads too.
@arm_case bl_part_above (1, 1, 1) NEVER (q::Float64) let r = q; if costly(n) > 1; r = r * costly(n); end; r end
# These stay in their arm: a live value in the condition, a name with a value that is no data, a
# call for its effect alone.
@arm_case bl_mixed NEVER (1, 0, 0) (q::Float64) let r = q; if n > 0 && q > 0; r = r * costly(n); end; r end
@arm_case bl_no_data NEVER (1, 0, 0) (q::Float64) let r = q, m = n; if m > 0; m = 7; r = r * costly(m); end; r + m end
@arm_case bl_effect NEVER (1, 0, 0) (q::Float64) let r = q; if n > 0; costly(n); end; r end
# Arrays. One that the block writes into or gives back stays in its arm.
@arm_case bl_rows (1, 0, 0) NEVER (q::V) let r = q; if n > 0; r = q .* costly_rows(n); end; r .+ 1.0 end
@arm_case bl_rows_name (1, 0, 0) NEVER (q::V) let r = q; if n > 0; a = costly_rows(n); r = q .* a .+ sum(a); end; r .+ 1.0 end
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
    for n in (3, -1, 3, 0, -1, 3), q in live(case)
        @test prepare!(cache, case.kernel; bound = (; n))(q) == case.plain(q, n)
    end
end

@testset "one program for all data" begin
    for kernel in (ba_nested, bl_arm, bl_both_arms)
        cache = PreparationCache()
        taken, other = (prepare!(cache, kernel; bound = (; n)) for n in (3, -1))
        @test taken.f === other.f
    end
end

@testset "what a call gives is the caller's" begin
    for kernel in (ba_rows, bl_rows, bl_given), n in (3, -1)
        prepared, q = prepare(kernel; bound = (; n)), [1.0, 2.0, 3.0]
        before = copy(prepared(q))
        prepared(q) .= NaN
        @test prepared(q) == before
    end
end

# Two results, as a value and its slope.
@kernel two_results(q::Float64, n::Int) = begin
    (value, slope) = let on = n >= 0
        if on
            (v, s) = n == 0 ? (-q, -1.0) : (n * log(q) - q - costly(n), n / q - 1)
            (v, s)
        else
            (-Inf, 0.0)
        end
    end
end
@testset "two results" begin
    for (n, binds) in zip(DATA, (1, 0, 0))
        COUNTED[] = 0
        kernel = prepare(two_results; want = (:value, :slope), bound = (; n))
        @test COUNTED[] == binds
        COUNTED[] = 0
        value, slope = kernel(1.3)
        @test COUNTED[] == 0
        @test (value, slope) == (n == 0 ? (-1.3, -1.0) : n > 0 ? (n * log(1.3) - 1.3 - costly(n), n / 1.3 - 1) : (-Inf, 0.0))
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
@kernel ba_would_fail(q::Float64, n::Int) = begin y = n < 0 ? q - failing(-3n) : q end
@kernel bl_would_fail(q::Float64, n::Int) = begin y = let r = q; if n < 0; r = r - failing(-3n); end; r end end
@kernel ba_undecided(q::Float64, n::Int) = begin y = undecided(n) ? q - costly(n) : q end
@kernel bl_undecided(q::Float64, n::Int) = begin y = let r = q; if undecided(n); r = r - costly(n); end; r end end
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
    for kernel in (ba_would_fail, bl_would_fail)
        COUNTED[] = 0
        @test prepared(kernel; bound = (; n = 3))(1.3) == 1.3
        @test COUNTED[] == 0
        failed = prepared(kernel; bound = (; n = -1))
        @test_throws "too large" failed(1.3)
    end
    for kernel in (ba_undecided, bl_undecided)
        failed = prepared(kernel; bound = (; n = 3))
        @test_throws "no answer" failed(1.3)
        @test prepared(kernel; bound = (; n = -1))(1.3) == 1.3
        @test prepared(kernel; bound = (; n = 2))(1.3) == 1.3 - costly(2)
    end
    for kernel in (ba_opaque, bl_opaque)
        COUNTED[] = 0
        excluded = prepared(kernel; bound = (; n = -1))
        @test excluded(1.3) == -1.3
        @test COUNTED[] == 0
        @test prepared(kernel; bound = (; n = 3))(1.3) == 3.0 * 1.3
    end
end

# How often the condition itself runs: at a preparation once for each value that it guards, and
# in a call as often as without bound data. In a block, a condition that does more than cheap
# arithmetic is such a value itself.
const ASKED = Ref(0)
asked(n) = (ASKED[] += 1; n >= 0)
@kernel ba_asked(q::Float64, n::Int) = begin y = asked(n) ? q - costly(n) : -Inf end
@kernel ba_asked_twice(q::Float64, n::Int) = begin y = asked(n) ? (q + costly(n)) * (q - costly(n + 1)) : -Inf end
@kernel bl_asked(q::Float64, n::Int) = begin y = let r = -Inf; if asked(n); r = (q + costly(n)) * (q - costly(n + 1)); end; r end end
@testset "the condition" begin
    asks(f) = (ASKED[] = 0; f(); ASKED[])
    for n in (3, -1), (kernel, guarded) in ((ba_asked, 1), (ba_asked_twice, 2))
        @test asks(() -> prepare(kernel; bound = (; n))) == guarded
        bound, free = prepare(kernel; bound = (; n)), prepare(kernel)
        @test asks(() -> bound(1.3)) == asks(() -> free(1.3, n)) == 1
    end
    for n in (3, -1)
        @test asks(() -> prepare(bl_asked; bound = (; n))) == 1
        bound = prepare(bl_asked; bound = (; n))
        @test asks(() -> bound(1.3)) == 0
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
