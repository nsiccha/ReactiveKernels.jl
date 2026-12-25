# AD preparation of a batched plate (`plate(spec; have, want, batched)`), and
# preparation for the plate's direct loop, decide a terminal branch once per
# call when its condition is a `Bool` held before the loop: an argument no
# batched port decides, or the value of a recipe that reads none
# (`_batched_decide_shared_branch`, `_batched_decided_cells`). It then runs one
# loop per arm. The claims: values and ordinary reverse derivatives are the
# cell's in both arms; the arm not taken is never evaluated; every statement
# runs once per coordinate and a batched argument is read as the cell reads
# it; an argument that is not a `Bool` behaves as it does in the cell.
# The decision belongs to the traversal, not to the program that holds it: a
# plate that an outer kernel calls is spliced into the outer program and is
# decided there, where an active input reaches its batched argument.
#
# The pass decides a held `Bool` only. A condition that is a call is outside
# its scope and stays in its cell, so what the cell's call does is unchanged:
# another argument type than the declared one selects its method, a method
# added after the plate was prepared is called, an element of a caller's array
# records or throws in every cell. That is the scope of this pass, not a rule
# about conditions: a pure invariant comparison may be decided once where its
# dispatch and observable behaviour are preserved. A kernel that wants this
# pass's decision names the condition as a value of its graph.
module PlateSharedBranchDecisionTests
using ReactiveKernels, DifferentiationInterface, Test
using ReactiveKernels: code_expr
import Enzyme

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
# Run the primal of the program handed to AD for access and exception tests.
ad_program(k, active = 1) = ReactiveKernels._ad_inline_plate_programs(k, active)
ad_plate(args...; kwargs...) = ad_program(plate(args...; kwargs...))

# A statement ahead of the branch, a named shared `Bool`, and two arms that
# each throw where the other is the one to take.
@kernel guarded(x::Float64, c::Float64) = begin
    positive::Bool = c > 0
    lx::Float64 = log(x)
    y::Float64 = positive ? sqrt(c) * lx : sqrt(-c) * x
end
native_guarded(x, c) = c > 0 ? sqrt(c) * log(x) : sqrt(-c) * x

const NAMED = Ref(0)
const CONDITIONS = Ref(0)
const AHEAD = Ref(0)
const TAKEN = Ref(0)
const OTHERWISE = Ref(0)
counted_positive(c) = (NAMED[] += 1; c > 0)
counted_condition(c) = (CONDITIONS[] += 1; c == 0 ? throw(ArgumentError("condition")) : c > 0)
counted_log(x) = (AHEAD[] += 1; log(x))
counted_taken(c, lx) = (TAKEN[] += 1; sqrt(c) * lx)
counted_otherwise(c, x) = (OTHERWISE[] += 1; sqrt(-c) * x)
# Counted statements around a branch on a named shared value.
@kernel counted(x::Float64, c::Float64) = begin
    positive::Bool = counted_positive(c)
    lx::Float64 = counted_log(x)
    y::Float64 = positive ? counted_taken(c, lx) : counted_otherwise(c, x)
end
# The same cell with the condition written as a call.
@kernel counted_call(x::Float64, c::Float64) = begin
    lx::Float64 = counted_log(x)
    y::Float64 = counted_condition(c) ? counted_taken(c, lx) : counted_otherwise(c, x)
end
function counts(f)
    NAMED[] = CONDITIONS[] = AHEAD[] = TAKEN[] = OTHERWISE[] = 0
    f()
    (; named = NAMED[], conditions = CONDITIONS[], ahead = AHEAD[], taken = TAKEN[],
       otherwise = OTHERWISE[])
end

# A `Bool` argument.
@kernel flagged(x::Float64, flag::Bool) = begin
    u::Float64 = log(x)
    y::Float64 = flag ? u + x : x - u
end

# A read-only vector that records each access, as a caller's own array type
# can observe them.
struct Recording <: AbstractVector{Float64}
    values::Vector{Float64}
    seen::Vector{Int}
end
Recording(values) = Recording(values, Int[])
Base.size(recording::Recording) = size(recording.values)
Base.getindex(recording::Recording, i::Int) =
    (push!(recording.seen, i); recording.values[i])

# Conditions that are calls. An element of a shared array that is the
# caller's: its `getindex` records, and throws from a given read on.
struct Threshold <: AbstractVector{Float64}
    value::Float64
    reads::Vector{Int}
    limit::Int
end
Base.size(::Threshold) = (1,)
function Base.getindex(threshold::Threshold, i::Int)
    checkbounds(threshold, i)
    push!(threshold.reads, i)
    length(threshold.reads) <= threshold.limit || throw(ArgumentError("threshold read"))
    threshold.value
end
@kernel by_element(x::Float64, c::AbstractVector{Float64}) = begin
    u::Float64 = log(x)
    y::Float64 = c[1] > 0 ? u + x : x - u
end
# A plain comparison, and a function with a method for another argument type
# than the kernel declares: that method records its calls and alternates.
@kernel by_comparison(x::Float64, c::Float64) = begin
    u::Float64 = log(x)
    y::Float64 = c > 0 ? u + x : x - u
end
# An argument type of the caller's whose comparison records each call.
struct Watched <: Real
    value::Float64
end
const WATCHED = Ref(0)
Base.:>(watched::Watched, y::Int) = (WATCHED[] += 1; watched.value > y)
const GATE_CALLS = Float64[]
gate(c::Real) = c > 0
gate(c::Float32) = (push!(GATE_CALLS, c); isodd(length(GATE_CALLS)))
@kernel by_gate(x::Float64, c::Float64) = begin
    u::Float64 = log(x)
    y::Float64 = gate(c) ? u + x : x - u
end
# A function that gains a more specific method after its plate is prepared.
const LATER_CALLS = Float64[]
later(c::Real) = c > 0
@kernel by_later(x::Float64, c::Float64) = begin
    u::Float64 = log(x)
    y::Float64 = later(c) ? u + x : x - u
end
const LATER_PLATE = ad_plate(by_later; have = (:x, :c), want = :y, batched = :x, reduce = nothing)
const LATER_BEFORE = LATER_PLATE([2.0, 3.0, 4.0], 1.0)
later(c::Float64) = (push!(LATER_CALLS, c); isodd(length(LATER_CALLS)))

# Two batched ports of different axes: the logarithm of `m` is recomputed
# only where its coordinate changes, in either loop.
@kernel two_axes(x::Float64, m::Float64, c::Float64) = begin
    positive::Bool = c > 0
    lm::Float64 = log(m)
    y::Float64 = positive ? sqrt(c) * (x + lm) : sqrt(-c) * x * m
end
native_two_axes(x, m, c) = c > 0 ? sqrt(c) * (x + log(m)) : sqrt(-c) * x * m

# A named value a batched port decides, and two branches on shared values.
@kernel by_cell(x::Float64, c::Float64) = begin
    large::Bool = x > 1
    y::Float64 = large ? c * x : c - x
end
@kernel two_branches(x::Float64, c::Float64, d::Float64) = begin
    first_positive::Bool = c > 0
    second_positive::Bool = d > 0
    a::Float64 = first_positive ? c * x : -x
    y::Float64 = second_positive ? a + d : a - x
end
@kernel adjusted(x::Float64, c::Float64) = begin
    positive::Bool = c > 0
    arm::Float64 = positive ? c*x : -x
    y::Float64 = arm + log(x)
end

# A decided plate called by an outer kernel, whose preparation splices it.
const decided_guarded = plate(guarded; have = (:x, :c), want = :y, batched = (:x,))
@kernel embedding(x::Vector{Float64}, c::Float64) = begin
    total::Float64 = decided_guarded(x, c)
    shifted::Float64 = total + c
end

# The same call by a kernel that takes any vector, so a caller's recording
# array reaches the spliced traversal.
@kernel embedding_any(x::AbstractVector{Float64}, c::Float64) = begin
    total::Float64 = decided_guarded(x, c)
    shifted::Float64 = total + c
end
# A plate of counted statements, called by an outer kernel.
const decided_counted = plate(counted; have = (:x, :c), want = :y, batched = (:x,))
@kernel embedding_counted(x::Vector{Float64}, c::Float64) = begin
    total::Float64 = decided_counted(x, c)
end
# Two plates in one outer kernel, each with its own shared value.
@kernel embedding_two(x::Vector{Float64}, c::Float64, d::Float64) = begin
    a::Float64 = decided_guarded(x, c)
    b::Float64 = decided_guarded(x, d)
    y::Float64 = a + b
end
# A batched argument the outer kernel computes from its input, and one no
# active input reaches.
doubled(x::Vector{Float64}) = 2.0 .* x
@kernel embedding_computed(x::Vector{Float64}, c::Float64) = begin
    z::Vector{Float64} = doubled(x)
    total::Float64 = decided_guarded(z, c)
end
@kernel embedding_beside(x::Float64, w::Vector{Float64}, c::Float64) = begin
    total::Float64 = decided_guarded(w, c)
    y::Float64 = total + x
end
# A plate that stores its cells, whose array the outer kernel reads.
const stored_guarded = plate(guarded; have = (:x, :c), want = :y, batched = (:x,), reduce = nothing)
@kernel embedding_stored(x::Vector{Float64}, c::Float64) = begin
    cells::Vector{Float64} = stored_guarded(x, c)
    total::Float64 = sum(cells)
end

# Branches whose arms are syntax leaves: the value of another statement, the
# batched argument itself, a literal.
@kernel named_arms(x::Float64, flag::Bool) = begin
    squared::Float64 = x * x
    y::Float64 = flag ? squared : x
end
@kernel literal_arm(x::Float64, flag::Bool) = begin
    doubled::Float64 = 2.0 * x
    y::Float64 = flag ? doubled : 1.5
end
const stored_named = plate(named_arms; have = (:x, :flag), want = :y, batched = :x, reduce = nothing)
@kernel embedding_named(x::Vector{Float64}, flag::Bool) = begin
    ys::Vector{Float64} = stored_named(x, flag)
    total::Float64 = sum(ys)
end

# A composition the stable rewrites compute in its stable form across two
# statements of one cell.
@kernel rewritten(x::Float64, c::Float64) = begin
    positive::Bool = c > 0
    t::Float64 = exp(x)
    y::Float64 = positive ? c * log(t) : -log(t)
end

# A program holds its loop twice: a direct copy for arrays of the plate's own
# shape, and the general one for anything Julia broadcasts. A decided loop is
# there three times: once per arm, and once as written for a value that is not a
# `Bool` when the program runs. Preparation decides the direct copy
# (`_batched_decided_cells`), and AD preparation the general loop as well.
loops(prepared) = count("for ", string(Base.remove_linenums!(deepcopy(code_expr(prepared)))))
const WRITTEN = 2
const PREPARED = 3 + 1
const DECIDED = 3 + 3

@testset "a batched plate decides a branch on a shared Bool once" begin
    k = plate(guarded; have = (:x, :c), want = :y, batched = (:x,))
    collected = plate(guarded; have = (:x, :c), want = :y, batched = (:x,), reduce = nothing)
    @test loops(k) == PREPARED
    @test loops(ad_program(k)) == DECIDED
    @test ad_program(k, 2) === k
    @test ad_program(k, (2,)) === k
    @test loops(ad_program(k, (2, 1))) == DECIDED
    @test loops(collected) == PREPARED
    @test loops(ad_program(collected)) == DECIDED

    @testset "values and ordinary reverse derivatives in both arms" begin
        for n in (1, 2, 1000), c in (1.7, -2.3)
            xs = [0.2 + abs(1.9 * sin(0.37 * i)) for i in 1:n]
            @test k(xs, c) ≈ sum(native_guarded(x, c) for x in xs)
            @test collected(xs, c) ≈ [native_guarded(x, c) for x in xs]
            slopes = ad_gradient(prepare_ad(k, BACKEND, xs, c; active = :x), xs, c)
            @test slopes ≈ (c > 0 ? sqrt(c) ./ xs : fill(sqrt(-c), n))
            shared = ad_gradient(prepare_ad(k, BACKEND, xs, c; active = :c), xs, c)
            @test shared ≈ (c > 0 ? sum(log, xs) / (2 * sqrt(c)) : -sum(xs) / (2 * sqrt(-c)))
        end
    end

    @testset "one preparation serves either arm and any length" begin
        xs = [0.5, 1.5, 2.5]
        prepared = prepare_ad(k, BACKEND, xs, 1.7; active = :x)
        @test ad_gradient(prepared, xs, 1.7) ≈ sqrt(1.7) ./ xs
        @test ad_gradient(prepared, xs, -2.3) ≈ fill(sqrt(2.3), 3)
        longer = collect(range(0.5, 3.0; length = 50))
        @test ad_gradient(prepared, longer, 1.7) ≈ sqrt(1.7) ./ longer
    end

    @testset "an empty plate" begin
        @test k(Float64[], 1.7) == 0.0
        @test k(Float64[], -2.3) == 0.0
        @test collected(Float64[], 1.7) == Float64[]
        @test isempty(ad_gradient(prepare_ad(k, BACKEND, [1.0], 1.7; active = :x), Float64[], 1.7))
    end
end

@testset "what a decided plate evaluates" begin
    k = ad_plate(counted; have = (:x, :c), want = :y, batched = (:x,))
    @test loops(k) == DECIDED
    xs = collect(range(0.5, 3.0; length = 40))
    # The named value once per call, as a recipe no batched port decides is
    # computed; the statement ahead of the branch and the arm taken once per
    # coordinate; the other arm never.
    @test counts(() -> k(xs, 1.7)) ==
        (named = 1, conditions = 0, ahead = 40, taken = 40, otherwise = 0)
    @test counts(() -> k(xs, -2.3)) ==
        (named = 1, conditions = 0, ahead = 40, taken = 0, otherwise = 40)
    @test counts(() -> k([2.0], 1.7)) ==
        (named = 1, conditions = 0, ahead = 1, taken = 1, otherwise = 0)
    # The decision adds no evaluation: an empty plate computes the named value
    # once, as it does where no branch reads it.
    @test counts(() -> k(Float64[], 1.7)) ==
        (named = 1, conditions = 0, ahead = 0, taken = 0, otherwise = 0)

    @testset "a batched argument is read as the cell reads it" begin
        pure = ad_plate(guarded; have = (:x, :c), want = :y, batched = :x)
        for c in (1.5, -1.5)
            recording = Recording([2.0, 3.0, 4.0])
            @test pure(recording, c) ≈ sum(native_guarded(x, c) for x in (2.0, 3.0, 4.0))
            @test recording.seen == [1, 2, 3]
        end
        collected = ad_plate(guarded; have = (:x, :c), want = :y, batched = :x, reduce = nothing)
        recording = Recording([2.0, 3.0, 4.0])
        @test collected(recording, 1.5) ≈ sqrt(1.5) .* log.([2.0, 3.0, 4.0])
        @test recording.seen == [1, 2, 3]
        recording = Recording(Float64[])
        @test pure(recording, 1.5) == 0.0
        @test isempty(recording.seen)
    end

    @testset "exceptions are the cell's" begin
        plain = ad_plate(guarded; have = (:x, :c), want = :y, batched = (:x,))
        # A statement of the first cell and of a later cell throws as it does
        # in the cell, in either arm.
        @test_throws DomainError plain([-1.0, 2.0], 1.7)
        @test_throws DomainError plain([1.0, -2.0], 1.7)
        @test_throws DomainError plain([-1.0, 2.0], -2.3)
        # The arm not taken would throw: it is not evaluated.
        @test plain([1.0, 2.0], 1.7) ≈ sqrt(1.7) * log(2.0)
        @test plain([1.0, 2.0], -2.3) ≈ sqrt(2.3) * 3.0
    end
end

@testset "a Bool argument is decided, any other value runs the cell" begin
    k = ad_plate(flagged; have = (:x, :flag), want = :y, batched = :x, reduce = nothing)
    @test loops(k) == DECIDED
    xs = [2.0, 3.0, 4.0]
    for flag in (true, false)
        recording = Recording(xs)
        @test k(recording, flag) ≈ [flag ? log(x) + x : x - log(x) for x in xs]
        @test recording.seen == [1, 2, 3]
    end
    # The program does not hold the kernel's annotation: an argument that is
    # not a `Bool` reaches the branch of every cell, as it does without the
    # decision. The first cell's statement comes first, an empty plate
    # evaluates no cell.
    @test_throws TypeError k(xs, 1)
    @test_throws DomainError k([-1.0, 2.0], 1)
    @test k(Float64[], 1) == Float64[]
end

@testset "a condition that is a call stays in the cell" begin
    @testset "an element of a shared array" begin
        # The caller's array is read by every cell, and a read that throws
        # raises: neither a value nor an arm is decided from the first read.
        k = ad_plate(by_element; have = (:x, :c), want = :y, batched = :x)
        @test loops(k) == WRITTEN
        for c in (-1.0, 1.0)
            threshold = Threshold(c, Int[], 100)
            expected = sum(c > 0 ? log(x) + x : x - log(x) for x in (2.0, 3.0, 4.0))
            @test k([2.0, 3.0, 4.0], threshold) ≈ expected
            @test threshold.reads == [1, 1, 1]
            failing = Threshold(c, Int[], 1)
            @test_throws ArgumentError k([2.0, 3.0, 4.0], failing)
            @test failing.reads == [1, 1]
            single = Threshold(c, Int[], 1)
            @test k([2.0], single) ≈ (c > 0 ? log(2.0) + 2.0 : 2.0 - log(2.0))
            @test single.reads == [1]
            unread = Threshold(c, Int[], 1)
            @test k(Float64[], unread) == 0.0
            @test isempty(unread.reads)
        end
    end

    @testset "a comparison" begin
        # This pass decides a held `Bool` and nothing else, so it hands this
        # plate to AD with its comparison in the cell. That is the pass's
        # scope, not a requirement: a pure invariant comparison may be decided
        # once where its dispatch and observable behaviour are preserved. So
        # the claims here hold for either program: the emission is bounded, the
        # comparison's method is the one the argument's type selects, the
        # cell's statement ahead of the branch throws first, and values and
        # ordinary reverse derivatives are the cell's in either arm.
        primal = plate(by_comparison; have = (:x, :c), want = :y, batched = :x, reduce = nothing)
        k = ad_program(primal)
        @test WRITTEN <= loops(k) <= DECIDED
        for xs in (Float64[], [2.0], [2.0, 3.0, 4.0]), c in (1.5, -1.5, 0.0, NaN, 1.5f0, -1.5f0, 1, -1)
            @test k(xs, c) == [c > 0 ? log(x) + x : x - log(x) for x in xs]
        end
        @test_throws DomainError k([-1.0, 2.0], 1.5)
        @test_throws DomainError k([2.0, -1.0], -1.5)
        # A comparison method that records is called by every cell, and by
        # none of an empty plate: its calls are effects a caller observes.
        for (xs, c) in (([2.0, 3.0, 4.0], 1.5), ([2.0, 3.0, 4.0], -1.5), ([2.0], 1.5), (Float64[], 1.5))
            WATCHED[] = 0
            @test k(xs, Watched(c)) == [c > 0 ? log(x) + x : x - log(x) for x in xs]
            @test WATCHED[] == length(xs)
        end
        summed = plate(by_comparison; have = (:x, :c), want = :y, batched = :x)
        @test WRITTEN <= loops(ad_program(summed)) <= DECIDED
        xs = [2.0, 3.0, 4.0]
        for c in (1.5, -1.5)
            slopes = ad_gradient(prepare_ad(summed, BACKEND, xs, c; active = :x), xs, c)
            @test slopes ≈ (c > 0 ? 1 ./ xs .+ 1 : 1 .- 1 ./ xs)
        end
    end

    @testset "a counting call" begin
        k = ad_plate(counted_call; have = (:x, :c), want = :y, batched = (:x,))
        @test loops(k) == WRITTEN
        xs = collect(range(0.5, 3.0; length = 40))
        @test counts(() -> k(xs, 1.7)) ==
            (named = 0, conditions = 40, ahead = 40, taken = 40, otherwise = 0)
        @test counts(() -> k(Float64[], 0.0)) ==
            (named = 0, conditions = 0, ahead = 0, taken = 0, otherwise = 0)
        # The first cell's logarithm throws before its condition would, and
        # its condition before the second cell's logarithm.
        @test_throws DomainError k([-1.0, 2.0], 0.0)
        @test_throws ArgumentError k([1.0, -2.0], 0.0)
    end

    @testset "a method for another argument type than the declared one" begin
        k = ad_plate(by_gate; have = (:x, :c), want = :y, batched = :x, reduce = nothing)
        @test loops(k) == WRITTEN
        xs = [2.0, 3.0, 4.0]
        empty!(GATE_CALLS)
        @test k(xs, 1.0) == [log(x) + x for x in xs]
        @test isempty(GATE_CALLS)
        # Called with a `Float32`, every cell calls that type's method, which
        # selects true, false, true.
        @test k(xs, 1.0f0) == [log(2.0) + 2.0, 3.0 - log(3.0), log(4.0) + 4.0]
        @test length(GATE_CALLS) == 3
    end

    @testset "a method added after the plate was prepared" begin
        xs = [2.0, 3.0, 4.0]
        @test LATER_BEFORE == [log(x) + x for x in xs]
        empty!(LATER_CALLS)
        @test LATER_PLATE(xs, 1.0) == [log(2.0) + 2.0, 3.0 - log(3.0), log(4.0) + 4.0]
        @test length(LATER_CALLS) == 3
    end
end

@testset "a decided plate over two axes recomputes by coordinate" begin
    primal = plate(two_axes; have = (:x, :m, :c), want = :y, batched = (:x, :m))
    @test ad_program(primal, 3) === primal
    @test loops(ad_program(primal, 2)) == DECIDED
    k = ad_program(primal)
    collected = ad_plate(two_axes; have = (:x, :m, :c), want = :y, batched = (:x, :m),
        reduce = nothing)
    @test loops(k) == DECIDED
    xs = [0.3, 0.9, 1.4, 2.2, 3.1]
    ms = [0.7 1.3 2.9]
    for c in (1.7, -2.3)
        expected = native_two_axes.(xs, ms, c)
        @test size(expected) == (5, 3)
        # The accesses are the cell's: `x` once per cell, column by column,
        # and `m` once per column for its logarithm and once per cell.
        rows, columns = Recording(xs), Recording(vec(ms))
        @test k(rows, reshape(columns, 1, 3), c) ≈ sum(expected)
        @test rows.seen == repeat(1:5, 3)
        @test columns.seen == repeat(1:3; inner = 6)
        @test collected(xs, ms, c) ≈ expected
        @test k(xs, ms, c) ≈ sum(expected)
        slopes = ad_gradient(prepare_ad(k, BACKEND, xs, ms, c; active = :m), xs, ms, c)
        @test slopes ≈ (c > 0 ? length(xs) * sqrt(c) ./ ms : fill(sqrt(-c) * sum(xs), 1, 3))
    end
end

@testset "branches the lowering leaves in the cell" begin
    # A named value that a batched port decides is each cell's own.
    cell = plate(by_cell; have = (:x, :c), want = :y, batched = (:x,))
    @test loops(ad_program(cell)) == WRITTEN
    for reduce in (:+, nothing)
        inner = plate(adjusted; have = (:x, :c), want = :y, batched = :x, reduce)
        @test ad_program(inner) === inner
    end
    @test cell([0.5, 1.5, 2.5], 2.0) ≈ (2.0 - 0.5) + 3.0 + 5.0
    both = plate(two_branches; have = (:x, :c, :d), want = :y, batched = (:x,))
    # The general loop keeps both; the direct one decides the last, its result.
    @test loops(ad_program(both)) == PREPARED
    for c in (1.5, -1.5), d in (0.5, -0.5)
        xs = [0.5, 1.5, 2.5]
        @test both(xs, c, d) ≈ sum((c > 0 ? c * x : -x) + (d > 0 ? d : -x) for x in xs)
    end
    # `simplify = false` skips the rewrites and not the decision.
    plain = plate(guarded; have = (:x, :c), want = :y, batched = (:x,), simplify = false)
    @test loops(ad_program(plain)) == DECIDED
    @test plain([0.5, 1.5], 1.7) ≈ sqrt(1.7) * (log(0.5) + log(1.5))
end

@testset "a decided plate spliced into an outer kernel" begin
    outer = prepare(embedding; have = (:x, :c), want = :shifted)
    @test loops(outer) == PREPARED
    @test !any(op -> op isa ReactiveKernels.PreparedKernel, outer.callables)
    xs = [0.5, 1.5, 2.5]
    for c in (1.7, -2.3)
        @test outer(xs, c) ≈ sum(native_guarded(x, c) for x in xs) + c
        slopes = ad_gradient(prepare_ad(outer, BACKEND, xs, c; active = :x), xs, c)
        @test slopes ≈ (c > 0 ? sqrt(c) ./ xs : fill(sqrt(-c), 3))
    end
    @test outer(Float64[], 1.7) == 1.7
end

@testset "the stable rewrites reach both loops" begin
    k = ad_plate(rewritten; have = (:x, :c), want = :y, batched = (:x,))
    @test loops(k) == DECIDED
    # `log(exp(x))` is `x`: finite where the exponential is not.
    @test k([800.0, 1.0], 2.0) == 1602.0
    @test k([800.0, 1.0], -2.0) == -801.0
end

@testset "a branch whose arms are names or literals" begin
    xs = [2.0, 3.0, 4.0]
    # A summed plate, and a caller that sums a stored plate.
    summed = plate(named_arms; have = (:x, :flag), want = :y, batched = (:x,))
    caller = prepare(embedding_named; have = (:x, :flag), want = :total)
    for k in (summed, caller)
        @test loops(ad_program(k)) == DECIDED
        prepared = prepare_ad(k, BACKEND, xs, true; active = :x)
        for flag in (true, false), data in (xs, Float64[])
            expected = sum(flag ? data .^ 2 : data)
            @test k(data, flag) == expected
            @test ad_program(k)(data, flag) == expected
            @test ad_gradient(prepared, data, flag) == (flag ? 2 .* data : ones(length(data)))
        end
    end
    stored = ad_program(stored_named)
    @test loops(stored) == DECIDED
    @test stored(xs, true) == xs .^ 2
    @test stored(xs, false) == xs
    recording = Recording(xs)
    @test stored(recording, false) == xs
    @test recording.seen == [1, 2, 3]
    # A literal arm.
    literal = plate(literal_arm; have = (:x, :flag), want = :y, batched = (:x,))
    @test loops(ad_program(literal)) == DECIDED
    prepared = prepare_ad(literal, BACKEND, xs, true; active = :x)
    for flag in (true, false)
        @test literal(xs, flag) == (flag ? 2 * sum(xs) : 1.5 * length(xs))
        @test ad_gradient(prepared, xs, flag) == (flag ? fill(2.0, 3) : zeros(3))
    end
end

@testset "a plate an outer kernel calls is decided where it stands" begin
    xs = [0.5, 1.5, 2.5]
    outer = prepare(embedding; have = (:x, :c), want = :shifted)
    # The outer program holds the plate's traversal; the program handed to AD
    # decides it there for a gradient in the observations, and is the outer
    # program itself for a gradient in the shared argument alone.
    @test loops(outer) == PREPARED
    @test loops(ad_program(outer)) == DECIDED
    @test loops(ad_program(outer, (2, 1))) == DECIDED
    @test ad_program(outer, 2) === outer
    for c in (1.7, -2.3)
        @test ad_program(outer)(xs, c) ≈ sum(native_guarded(x, c) for x in xs) + c
        shared = ad_gradient(prepare_ad(outer, BACKEND, xs, c; active = :c), xs, c)
        @test shared ≈ 1 + (c > 0 ? sum(log, xs) / (2 * sqrt(c)) : -sum(xs) / (2 * sqrt(-c)))
        both = ad_gradient(prepare_ad(outer, BACKEND, xs, c; active = (:x, :c)), xs, c)
        @test both[1] ≈ (c > 0 ? sqrt(c) ./ xs : fill(sqrt(-c), 3))
        @test both[2] ≈ shared
    end
    @test ad_program(outer)(Float64[], 1.7) == 1.7

    @testset "reads, evaluations and exceptions are the cell's" begin
        any_vector = ad_program(prepare(embedding_any; have = (:x, :c), want = :shifted))
        @test loops(any_vector) == DECIDED
        for c in (1.5, -1.5)
            recording = Recording([2.0, 3.0, 4.0])
            @test any_vector(recording, c) ≈ sum(native_guarded(x, c) for x in (2.0, 3.0, 4.0)) + c
            @test recording.seen == [1, 2, 3]
        end
        recording = Recording(Float64[])
        @test any_vector(recording, 1.5) == 1.5
        @test isempty(recording.seen)
        @test_throws DomainError any_vector([-1.0, 2.0], 1.7)
        @test_throws DomainError any_vector([1.0, -2.0], 1.7)
        @test_throws DomainError any_vector([-1.0, 2.0], -2.3)
        @test any_vector([1.0, 2.0], -2.3) ≈ sqrt(2.3) * 3.0 - 2.3

        counting = ad_program(prepare(embedding_counted; have = (:x, :c), want = :total))
        @test loops(counting) == DECIDED
        forty = collect(range(0.5, 3.0; length = 40))
        @test counts(() -> counting(forty, 1.7)) ==
            (named = 1, conditions = 0, ahead = 40, taken = 40, otherwise = 0)
        @test counts(() -> counting(forty, -2.3)) ==
            (named = 1, conditions = 0, ahead = 40, taken = 0, otherwise = 40)
        @test counts(() -> counting(Float64[], 1.7)) ==
            (named = 1, conditions = 0, ahead = 0, taken = 0, otherwise = 0)
    end

    @testset "each plate of an outer kernel on its own value" begin
        two = prepare(embedding_two; have = (:x, :c, :d), want = :y)
        @test loops(two) == 2 * PREPARED
        @test loops(ad_program(two)) == 2 * DECIDED
        @test ad_program(two, (2, 3)) === two
        for c in (1.7, -2.3), d in (0.6, -0.4)
            expected = sum(native_guarded(x, c) + native_guarded(x, d) for x in xs)
            @test two(xs, c, d) ≈ expected
            @test ad_program(two)(xs, c, d) ≈ expected
            slopes = ad_gradient(prepare_ad(two, BACKEND, xs, c, d; active = :x), xs, c, d)
            slope(v) = v > 0 ? sqrt(v) ./ xs : fill(sqrt(-v), 3)
            @test slopes ≈ slope(c) .+ slope(d)
        end
    end

    @testset "what an active input reaches" begin
        # A batched argument the outer kernel computes from the active input.
        computed = prepare(embedding_computed; have = (:x, :c), want = :total)
        @test loops(ad_program(computed)) == DECIDED
        @test ad_program(computed, 2) === computed
        for c in (1.7, -2.3)
            slopes = ad_gradient(prepare_ad(computed, BACKEND, xs, c; active = :x), xs, c)
            @test slopes ≈ (c > 0 ? sqrt(c) ./ xs : fill(2 * sqrt(-c), 3))
        end
        # A batched argument no active input reaches keeps its traversal.
        beside = prepare(embedding_beside; have = (:x, :w, :c), want = :y)
        @test ad_program(beside, 1) === beside
        @test ad_program(beside, (1, 3)) === beside
        @test loops(ad_program(beside, 2)) == DECIDED
    end

    @testset "a stored plate whose array the outer kernel reads" begin
        stored = prepare(embedding_stored; have = (:x, :c), want = :total)
        @test loops(ad_program(stored)) == DECIDED
        for c in (1.7, -2.3)
            @test ad_program(stored)(xs, c) ≈ sum(native_guarded(x, c) for x in xs)
            slopes = ad_gradient(prepare_ad(stored, BACKEND, xs, c; active = :x), xs, c)
            @test slopes ≈ (c > 0 ? sqrt(c) ./ xs : fill(sqrt(-c), 3))
        end
    end
end
end
