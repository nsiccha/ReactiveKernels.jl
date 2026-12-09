module BranchRegionsNonallocatingTests
# A top-level lazy branch whose arms call children holding a scan or a plate
# (`_BranchRegion`, src/branch_regions.jl). Each arm is lowered from its own
# graph inside an `if`, so its scan, plates and dotted calls take the enclosing
# kernel's buffers, and only the taken arm runs. An arm that passes a computed
# argument to such a child is given its graph too (`_kernel_arm_bound_arguments`,
# src/authoring.jl). Runs through `test/run_nonallocating_integration.jl`
# (MutatingFunctions).
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
using ReactiveKernels: LogExpFunctions
import Enzyme

# Σ_i (n - i + 1) v_i: the sum of the running sums of v, from a scan that
# keeps its history rather than collecting an output array, so the arm alone
# allocates nothing in a non-allocating kernel.
@kernel weighted_cumulative(xs) = begin
    n = length(xs)
    totals = scan(1:n; init = (running = 0.0, total = 0.0), history = 0.0) do carry, i, earlier
        running = carry.running + xs[i]
        total = carry.total + running
        ((running = running, total = total), total)
    end
    return n == 0 ? 0.0 : totals[n]
end

@kernel first_partial(xs) = begin
    partial = scan(xs; init = 0.0, history = 0.0) do carry, x, earlier
        next = carry + x
        (next, next)
    end
    head = partial[1]
    return head
end

# Both arms pass a computed argument to a scan child; the else arm binds a
# local before its value.
@kernel selected(xs, k) = begin
    shifted = xs .+ 1.0
    return if k <= 2
        weighted_cumulative(log.(shifted))
    else
        squares = weighted_cumulative(shifted .^ 2)
        2.0 * squares
    end
end

# A nested branch: its arms are regions of their own.
@kernel nested(xs, k) = begin
    shifted = xs .+ 1.0
    value = if k <= 0
        0.0
    elseif k <= 2
        weighted_cumulative(log.(shifted))
    else
        2.0 * weighted_cumulative(shifted .^ 2)
    end
    return value
end

# The branch spliced into a caller.
@kernel caller(xs, k) = begin
    doubled = xs .* 2.0
    inner = selected(doubled, k)
    return inner
end

# An arm that throws when taken on an empty input.
@kernel guarded(xs, flag) = begin
    v = flag > 0 ? first_partial(xs) : 0.0
    return v
end

# The else arm reads no input; a step after the branch reads only its result.
@kernel guarded_fill(xs, flag) = begin
    v = flag > 0 ? first_partial(xs) : 0.0
    w = fill(v, 3)
    total = sum(w)
    return total
end

# A plate inside every cell of the arm's child: the inner plate keeps a plate
# lane, as it does without the branch.
@kernel lane_inner(u::Vector{Float64}, rows) = begin
    terms = plate(rows) do row
        scaled = plate(row) do x
            u[1] * x + u[2]
        end
        LogExpFunctions.logsumexp(scaled) - sum(scaled)
    end
    total = sum(terms)
end
@kernel branch_inner(u::Vector{Float64}, rows, k) = begin
    total = k > 0 ? lane_inner(u, rows) : 0.0
end

# One entry over two argument forms, the branch decided by the argument
# types: for a matrix `x` the else arm is ruled out, and it cannot be typed
# there (a matrix has no `x(i)`). The plate over the branch's result reads it
# concretely all the same.
@kernel column_weights(x, w) = begin
    out = plate(1:size(x, 2)) do j
        sum(w[i] * x[i, j] for i in 1:size(x, 1); init = 0.0)
    end
    return out
end
@kernel called_weights(x, w) = begin
    out = plate(eachindex(w)) do i
        w[i] * x(i)
    end
    return out
end
@kernel decided(x, w) = begin
    v = typeof(x) <: AbstractMatrix ? column_weights(x, w) : called_weights(x, w)
    return v
end
@kernel decided_steps(x, w) = begin
    v = decided(x, w)
    steps = plate(eachindex(v)) do j
        j == 1 ? v[1] : v[j] - v[j - 1]
    end
    total = sum(steps .* steps)
    return total
end

weights(n) = collect(n:-1:1)
reference(xs, k) = k <= 2 ? sum(weights(length(xs)) .* log.(xs .+ 1)) :
    2 * sum(weights(length(xs)) .* (xs .+ 1) .^ 2)
dreference(xs, k) = k <= 2 ? weights(length(xs)) ./ (xs .+ 1) :
    4 .* weights(length(xs)) .* (xs .+ 1)
nested_reference(xs, k) = k <= 0 ? 0.0 : reference(xs, k)
nested_dreference(xs, k) = k <= 0 ? zero(xs) : dreference(xs, k)

regions(kernel) = count(r -> r.op isa ReactiveKernels._BranchRegion,
    ReactiveKernels._branch_regions(ReactiveKernels._lowering_plan(kernel.plan)).recipes)
plate_lanes(kernel) = count(op -> op isa ReactiveKernels._NonallocPlateLane, kernel.callables)
gradient!(prep, g, args...) = ad_value_and_gradient!(prep, g, args...)
# Specialized on its arguments, so it counts what the call allocates. Julia
# does not specialize a Vararg that is only passed on: the splat is then
# dynamic and boxes each immutable argument per call (an `Int` here, or a whole
# prepared gradient), so the count grew with the size of the prepared object.
function bytes(f::F, args::Vararg{Any,N}) where {F,N}
    for _ in 1:3
        f(args...)
    end
    @allocated f(args...)
end

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

@testset "a lazy branch over scan children keeps its arms' buffers" begin
    cases = ((selected, reference, dreference, (1, 3), 1),
             (nested, nested_reference, nested_dreference, (0, 2, 3), 1),
             (caller, (x, k) -> reference(2 .* x, k),
                      (x, k) -> 2 .* dreference(2 .* x, k), (1, 3), 1))
    for (spec, value_of, gradient_of, ks, count) in cases
        kernel = prepare(spec)
        @test regions(kernel) == count
        gradient_bytes = Int[]
        for n in (4, 64)
            xs = collect(range(0.5; step = 0.25, length = n))
            saved = copy(xs)
            for k in ks
                run = prepare_nonallocating(spec, xs, k)
                prep = prepare_ad(run, BACKEND, xs, k; active = :xs)
                g = zero(xs)
                @test kernel(xs, k) ≈ value_of(xs, k)
                @test run(xs, k) ≈ value_of(xs, k)
                @test bytes(run, xs, k) == 0
                value, _ = ad_value_and_gradient!(prep, g, xs, k)
                @test value ≈ value_of(xs, k)
                @test g ≈ gradient_of(xs, k)
                push!(gradient_bytes, bytes(gradient!, prep, g, xs, k))
                @test xs == saved
            end
        end
        # The differentiated program allocates a fixed amount whatever the
        # length; nothing per element.
        half = length(gradient_bytes) ÷ 2
        @test gradient_bytes[1:half] == gradient_bytes[half+1:end]
    end
end

@testset "only the taken arm of a branch region runs" begin
    for build in (prepare, prepare_nonallocating)
        kernel = build(guarded)
        @test kernel(Float64[], 0) == 0.0
        @test kernel([2.0, 3.0], 1) == 2.0
        @test_throws BoundsError kernel(Float64[], 1)
    end
end

@testset "a branch region's result stays active in the differentiated program" begin
    # One arm computes the result from the active input and the other sets a
    # constant; the step after the branch reads only the result. Read as one
    # arm after the other, the result looked free of the inputs and that step
    # was folded to its value at the preparation point.
    xs = [2.0, 3.0, 4.0]
    @test regions(prepare(guarded_fill)) == 1
    run = prepare_nonallocating(guarded_fill, xs, 1)
    prep = prepare_ad(run, BACKEND, xs, 1; active = :xs)
    g = zero(xs)
    for point in ([2.0, 3.0, 4.0], [5.0, 1.0, 1.0])
        value, _ = ad_value_and_gradient!(prep, g, point, 1)
        @test value == 3 * point[1]
        @test g == [3.0, 0.0, 0.0]
        @test run(point, 1) == 3 * point[1]
        value, _ = ad_value_and_gradient!(prep, g, point, 0)
        @test value == 0.0
        @test g == zeros(3)
    end
end

@testset "a branch decided by the argument types keeps its result typed" begin
    # Its value takes the type inference gives the whole branch, not the join
    # with the arm it rules out, which was `Any` here: every value read from
    # the branch lost its type, and the plate over it kept an untyped lane
    # slot, which a strict preparation refused (snag built-and-evalua-01aba0ef).
    x = [0.5 -1.0 2.0 0.25; 1.5 0.75 -0.5 1.0; -0.25 2.0 1.0 0.5]
    w = [0.3, -0.7, 1.1]
    D = [i == j ? 1.0 : i == j + 1 ? -1.0 : 0.0 for i in 1:4, j in 1:4]
    total(w) = sum(abs2, D * (x' * w))
    @test regions(prepare(decided)) == 1
    run = prepare_nonallocating(decided_steps, x, w; type_stability = :error)
    @test run(x, w) ≈ total(w)
    @test bytes(run, x, w) == 0
    prep = prepare_ad(run, BACKEND, x, w; active = :w)
    g = zero(w)
    value, _ = ad_value_and_gradient!(prep, g, x, w)
    @test value ≈ total(w)
    @test g ≈ 2 .* (x * (D' * (D * (x' * w))))
end

@testset "an arm's inner plates keep their plate lanes" begin
    u = [0.7, -0.3]
    rows = [collect(range(-0.4; step = 0.3, length = n)) for n in (5, 3, 7, 2)]
    plain = prepare(lane_inner; have = (:u, :rows), want = :total)
    branched = prepare(branch_inner; have = (:u, :rows, :k), want = :total)
    @test regions(branched) == 1
    run = prepare_nonallocating(plain, u, rows)
    run_branched = prepare_nonallocating(branched, u, rows, 1)
    @test plate_lanes(run_branched) == plate_lanes(run) >= 1
    @test run_branched(u, rows, 1) ≈ plain(u, rows)
    @test run_branched(u, rows, 0) == 0.0
    @test bytes(run_branched, u, rows, 1) == bytes(run, u, rows)
    prep = prepare_ad(run, BACKEND, u, rows; active = :u)
    prep_branched = prepare_ad(run_branched, BACKEND, u, rows, 1; active = :u)
    g, g_branched = zero(u), zero(u)
    ad_value_and_gradient!(prep, g, u, rows)
    ad_value_and_gradient!(prep_branched, g_branched, u, rows, 1)
    @test g_branched ≈ g
    @test bytes(gradient!, prep_branched, g_branched, u, rows, 1) ==
          bytes(gradient!, prep, g, u, rows)
end
end
