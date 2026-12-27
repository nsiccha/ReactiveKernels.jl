using ReactiveKernels
using Test

if !isdefined(@__MODULE__, :AuthoredScanFixtures)
    include(joinpath(@__DIR__, "fixtures", "authored_scan.jl"))
end
using .AuthoredScanFixtures: authored_scan_arma, _authored_scan_reference,
    authored_scan_lockstep, _authored_scan_lockstep_reference,
    authored_scan_lazy_branch, prepared_authored_scan_nonempty

_authored_scan_allocated(k, args::Vararg{Any,N}) where {N} = @allocated k(args...)
# Specialized on a plain function's type, which Julia does not do for `k` above.
_authored_scan_allocated_function(f::F, args::Vararg{Any,N}) where {F,N} =
    @allocated f(args...)
_authored_scan_output_buffer(xs, n) = similar(xs, eltype(xs), n)
_authored_scan_mixed(x) = Base.inferencebarrier(x > 2 ? 1.5 : 1)

@testset "authored scan composes with a lazy empty branch" begin
    mat = [1.0 0.2 0.1; 2.0 0.3 0.4; 3.0 0.5 0.6]
    positions = collect(1:3)
    expected = [1.0, 3.0, 7.0]
    weights = prepare(authored_scan_lazy_branch; want = :weights)
    total = prepare(authored_scan_lazy_branch; want = :total)
    @test prepared_authored_scan_nonempty(mat, positions) == expected
    @test weights(mat, positions, 3) == expected
    @test total(mat, positions, 3) == sum(expected)

    empty_mat, empty_positions = zeros(Float64, 0, 1), Int[]
    @test weights(empty_mat, empty_positions, 0) == Float64[]
    @test total(empty_mat, empty_positions, 0) == 0.0
    # The prepared scan itself accepts the empty schedule the live arm passes.
    @test weights(empty_mat, empty_positions, 1) == Float64[]

    qualified = AuthoredScanFixtures.QualifiedScanBinding.prepared
    @test qualified([1.0, 2.0, 3.0]) == [1.0, 3.0, 6.0]
    @test count(r -> r.op isa ReactiveKernels._AuthoredScanOp,
                qualified.plan.recipes) == 1
    unbound = AuthoredScanFixtures.BareScanWithoutBinding.prepared
    @test_throws UndefVarError unbound([1.0, 2.0, 3.0])
end

@testset "authored scan native step lowering" begin
    q = [0.2, 0.7, -0.3]
    for series in ([0.5], sin.(1:200)), bound in ((;), (; series))
        errors = _authored_scan_reference(q, series)
        pointwise = -0.5 .* errors.^2
        args = isempty(bound) ? (q, series) : (q,)
        for (want, expected) in (
                (:errors, errors), (:total, sum(pointwise)),
                ((:pointwise, :total), (pointwise, sum(pointwise))),
                ((:errors, :pointwise, :total), (errors, pointwise, sum(pointwise))))
            k = prepare(authored_scan_arma; want, bound)
            actual = k(args...)
            @test want isa Tuple ? all(isapprox.(actual, expected)) : actual ≈ expected
            scan_recipe = only(r for r in k.plan.recipes
                               if r.op isa ReactiveKernels._AuthoredScanOp)
            @test length(scan_body(scan_recipe).want) == 2
        end
    end

    @kernel scalar_carry_scan(xs) = begin
        cumulative = scan(xs; init = 0) do carry, x
            next = carry + x
            (next, next)
        end
        return cumulative
    end
    scalar = prepare(scalar_carry_scan)
    @test scalar([0.5, 1.0, 2.0]) == [0.5, 1.5, 3.5]
    @test scalar([1, 2, 3]) == [1, 3, 6]
    @test scalar(Float64[]) isa Vector{Float64} && isempty(scalar(Float64[]))
    @test scalar(Int[]) isa Vector{Int} && isempty(scalar(Int[]))

    # Only the returned vector should allocate, never per-step boxed carries.
    series = sin.(1:200)
    k = prepare(authored_scan_arma; want = :errors, bound = (; series))
    k(q)
    _authored_scan_allocated(k, q)
    @test _authored_scan_allocated(k, q) <= sizeof(series) + 256
end

@testset "authored scan streams into a scalar plate reduction" begin
    q, series = [0.2, 0.7, -0.3], sin.(1:200)
    for bound in ((;), (; series))
        k = prepare(authored_scan_arma; bound)
        args = isempty(bound) ? (q, series) : (q,)
        k(args...)
        _authored_scan_allocated(k, args...)
        @test _authored_scan_allocated(k, args...) == 0
        @test prepare(authored_scan_arma)(q, Float64[]) === 0.0
    end

    @kernel scan_broadcast_consumer(xs, weights, offset::Float64) = begin
        cumulative = scan(xs; init = 0.0) do carry, x
            next = carry + x
            (next, next)
        end
        # This input becomes available after the scan in authored order.
        scale::Float64 = exp(offset)
        pointwise = plate(cumulative, weights, scale) do x, w, s
            x * w / s
        end
        total = sum(pointwise)
        extra = sum(abs2, cumulative)
        return total
    end
    xs = [1.0, 2.0, 3.0]
    for weights in (2.0, [2.0], [2.0, 3.0, 4.0])
        expected = sum(cumsum(xs) .* weights ./ exp(0.5))
        @test prepare(scan_broadcast_consumer)(xs, weights, 0.5) ≈ expected
        # A separate scan consumer keeps its vector and its own result.
        k = prepare(scan_broadcast_consumer; want = (:total, :extra))
        total, extra = k(xs, weights, 0.5)
        @test total ≈ expected
        @test extra == sum(abs2, cumsum(xs))
    end
    @test_throws DimensionMismatch prepare(scan_broadcast_consumer)(xs, ones(2), 0.5)

    @kernel scan_ref_consumer(xs) = begin
        cumulative = scan(xs; init = 0.0) do carry, x
            next = carry + x
            (next, next)
        end
        pointwise = plate(xs) do x
            x + sum(cumulative)
        end
        return sum(pointwise)
    end
    @test prepare(scan_ref_consumer)(xs) == sum(xs .+ sum(cumsum(xs)))

    @kernel scan_scalar_consumer(xs, offset::Float64) = begin
        cumulative = scan(xs; init = 0.0) do carry, x
            next = carry + x
            (next, next)
        end
        scale::Float64 = exp(offset)
        pointwise = plate(cumulative, scale) do x, s
            log_scale = log(s)
            x / s - log_scale
        end
        return sum(pointwise)
    end
    scalar = prepare(scan_scalar_consumer)
    @test scalar(xs, 0.5) ≈ sum(cumsum(xs) ./ exp(0.5) .- 0.5)
    scalar(xs, 0.5)
    _authored_scan_allocated(scalar, xs, 0.5)
    @test _authored_scan_allocated(scalar, xs, 0.5) == 0

    @kernel scan_inside_plate(xs::Vector{Float64}, shifts::Vector{Float64}) = begin
        totals = plate(shifts) do m
            values = scan(xs; init = 0.0) do carry, x
                next = carry + x + m
                (next, next)
            end
            sum(values)
        end
        return totals
    end
    @test prepare(scan_inside_plate)(xs, [0.0, 1.0]) == [10.0, 16.0]

    @kernel mixed_scan_consumer(xs) = begin
        cumulative = scan(xs; init = 0.0) do carry, x
            next = carry + x
            (next, next)
        end
        pointwise = plate(cumulative) do x
            _authored_scan_mixed(x)
        end
        total = sum(pointwise)
        return total
    end
    fused = prepare(mixed_scan_consumer; want = (:pointwise, :total))(xs)
    materialized = prepare(mixed_scan_consumer;
        want = (:cumulative, :pointwise, :total))(xs)
    @test fused == ([1, 1.5, 1.5], 4.0)
    @test fused == materialized[2:3]
    @test typeof(fused[1]) == typeof(materialized[2])

    @kernel scan_plate_chain(xs, weights) = begin
        cumulative = scan(xs; init = 0.0) do carry, x
            next = carry + x
            (next, next)
        end
        scaled = plate(cumulative, weights) do x, w
            x * w
        end
        pointwise = plate(scaled) do x
            x^2
        end
        return sum(pointwise)
    end
    chain = prepare(scan_plate_chain)
    @test chain(xs, 2.0) == sum(abs2, 2 .* cumsum(xs))
    @test chain(xs, [2.0]) == sum(abs2, 2 .* cumsum(xs))
    @test_throws DimensionMismatch chain(xs, ones(2))
end

@testset "authored scan advances multiple sequences in lockstep" begin
    a, b = [0.9, 0.8, 0.5, -0.2], [1.0, -0.5, 0.2, 0.7]
    seq = _authored_scan_lockstep_reference(a, b)
    pointwise = -0.5 .* seq.^2
    for bound in ((;), (; a), (; a, b))
        args = isempty(bound) ? (a, b) :
               (haskey(bound, :b) ? () : (b,))
        for (want, expected) in (
                (:seq, seq), (:total, sum(pointwise)),
                ((:seq, :total), (seq, sum(pointwise))))
            k = prepare(authored_scan_lockstep; want, bound)
            actual = k(args...)
            @test want isa Tuple ? all(isapprox.(actual, expected)) : actual ≈ expected
        end
    end

    # The concrete posteriordb `prophet` logistic-trend recurrence:
    # m_i = m_{i-1} + (t_change[i] - m_{i-1}) * r[i], with t_change and r both
    # per-step sequences (one data, one parameter-derived).
    @kernel logistic_gamma(tchange::Vector{Float64}, r::Vector{Float64}, m0::Float64) = begin
        m = scan(tchange, r; init = m0) do carry, tc, rr
            next = carry + (tc - carry) * rr
            (next, next)
        end
        return m
    end
    gamma_ref(tchange, r, m0) = begin
        m = similar(tchange); c = m0
        for i in eachindex(tchange, r); c = c + (tchange[i] - c) * r[i]; m[i] = c; end
        m
    end
    tchange, r = [1.0, 2.0, 4.0, 8.0], [0.5, 0.25, 0.5, 0.1]
    kg = prepare(logistic_gamma)
    @test kg(tchange, r, 0.0) ≈ gamma_ref(tchange, r, 0.0)
    @test kg(tchange, r, 3.0) ≈ gamma_ref(tchange, r, 3.0)
    # Iterated sequences must share axes (lockstep): a length mismatch throws.
    @test_throws DimensionMismatch kg(tchange, [0.5, 0.25], 0.0)

    # Two iterated sequences PLUS a Ref-shared scalar gain.
    @kernel linrec(a::Vector{Float64}, b::Vector{Float64}, g::Float64) = begin
        s = scan(a, b; init = 0.0) do carry, ai, bi
            next = g * (ai * carry + bi)
            (next, next)
        end
        return s
    end
    linrec_ref(a, b, g) = begin
        s = similar(a); c = 0.0
        for i in eachindex(a, b); c = g * (a[i] * c + b[i]); s[i] = c; end
        s
    end
    kl = prepare(linrec)
    @test kl(a, b, 0.5) ≈ linrec_ref(a, b, 0.5)

    # A NamedTuple carry threads two derived quantities across both sequences.
    @kernel two_seq_nt(xs::Vector{Float64}, ys::Vector{Float64}) = begin
        out = scan(xs, ys; init = (; p = 0.0, q = 1.0)) do carry, x, y
            p2 = carry.p + x
            q2 = carry.q * y
            ((; p = p2, q = q2), p2 + q2)
        end
        return out
    end
    nt_ref(xs, ys) = begin
        o = similar(xs); p = 0.0; q = 1.0
        for i in eachindex(xs, ys); p += xs[i]; q *= ys[i]; o[i] = p + q; end
        o
    end
    @test prepare(two_seq_nt)([1.0, 2.0, 3.0], [2.0, 0.5, 4.0]) ≈
        nt_ref([1.0, 2.0, 3.0], [2.0, 0.5, 4.0])

    # An iterated (non-Ref) sequence may not follow a Ref(...) shared operand.
    @test_throws "iterated sequences must precede" (@eval @kernel bad_order(
            xs::Vector{Float64}, g::Float64, ys::Vector{Float64}) = begin
        s = scan(xs, Ref(g), ys; init = 0.0) do carry, x, gg, y
            (carry + x * gg + y, carry)
        end
        return s
    end)
end

@testset "authored scan over an empty sequence" begin
    q = [0.2, 0.7, -0.3]
    # The scan port is an empty vector of the step's output type, a fused plate
    # consumer sums nothing, and every output stays concretely inferred.
    for (want, expected) in (
            (:errors, Float64[]), (:total, 0.0),
            ((:pointwise, :total), (Float64[], 0.0)),
            ((:errors, :pointwise, :total), (Float64[], Float64[], 0.0)))
        k = prepare(authored_scan_arma; want)
        actual = k(q, Float64[])
        @test actual == expected
        @test typeof(actual) == typeof(expected)
        @test only(Base.return_types(k, Tuple{Vector{Float64},Vector{Float64}})) ==
            typeof(expected)
    end
    @test prepare(authored_scan_arma; bound = (; series = Float64[]))(q) === 0.0
    @test prepare(authored_scan_lockstep; want = (:seq, :total))(
        Float64[], Float64[]) == (Float64[], 0.0)
    @test_throws DimensionMismatch prepare(authored_scan_lockstep)(Float64[], [1.0])

    # A NamedTuple carry holding a vector, iterating matrix rows.
    empty_weights = prepared_authored_scan_nonempty(zeros(Float64, 0, 1), Int[])
    @test empty_weights isa Vector{Float64} && isempty(empty_weights)
    @test only(Base.return_types(prepared_authored_scan_nonempty,
                                 Tuple{Matrix{Float64},Vector{Int}})) == Vector{Float64}

    # Position batching runs the scan through its operation, not the inlined loop.
    @kernel positioned_scan(xs::Vector{Float64}, position::Float64) = begin
        values = scan(xs; init = 0.0) do carry, x
            next = carry + position * x
            (next, next)
        end
        total::Float64 = sum(values)
        return total
    end
    batch = vectorize(positioned_scan; batched = :position, want = :total)
    @test batch(Float64[], [1.0, 2.0]) == [0.0, 0.0]
    @test batch([1.0, 2.0], [1.0, 2.0]) == [4.0, 8.0]
end

# The PD-turnover recurrence written inline in its graph over the two sequences
# it consumes: an empty schedule yields the init-only trajectory without a lazy
# arm, and the lockstep form matches the packed `eachrow(hcat(...))` spelling.
@kernel authored_scan_turnover(pd, conc_mid::Vector{Float64}, dts::Vector{Float64}) = begin
    kin = pd.baseline * pd.kout
    updated = scan(conc_mid, dts;
            init = pd.baseline) do previous, concentration, dt
        c2 = pd.kout * (1 + concentration /
            (pd.theta1 * concentration + pd.theta2))
        steady = kin / c2
        next = (previous - steady) * exp(-c2 * dt) + steady
        (next, next)
    end
    trajectory = vcat([pd.baseline], updated)
    return trajectory
end

@kernel authored_scan_turnover_packed(pd, conc_mid::Vector{Float64}, dts::Vector{Float64}) = begin
    kin = pd.baseline * pd.kout
    steps = hcat(conc_mid, dts)
    updated = scan(eachrow(steps);
            init = pd.baseline) do previous, row
        concentration = row[1]
        dt = row[2]
        c2 = pd.kout * (1 + concentration /
            (pd.theta1 * concentration + pd.theta2))
        steady = kin / c2
        next = (previous - steady) * exp(-c2 * dt) + steady
        (next, next)
    end
    trajectory = vcat([pd.baseline], updated)
    return trajectory
end

@testset "a lockstep scan recurrence lives inline in its graph" begin
    pd = (; baseline = 100.0, kout = 0.3, theta1 = 1.2, theta2 = 40.0)
    lockstep = prepare(authored_scan_turnover)
    packed = prepare(authored_scan_turnover_packed)
    @test lockstep(pd, Float64[], Float64[]) == [pd.baseline]
    @test packed(pd, Float64[], Float64[]) == [pd.baseline]
    conc, dts = abs.(sin.(1:40)) .* 50, fill(0.1, 40)
    @test lockstep(pd, conc, dts) == packed(pd, conc, dts)
    @test only(Base.return_types(lockstep,
        Tuple{typeof(pd),Vector{Float64},Vector{Float64}})) == Vector{Float64}
    # The lockstep form does not build the packed matrix.
    lockstep(pd, conc, dts); packed(pd, conc, dts)
    @test _authored_scan_allocated(lockstep, pd, conc, dts) <
        _authored_scan_allocated(packed, pd, conc, dts)
end

# The same trajectory with the initial value inside the scan: one n + 1 buffer,
# `[pd.baseline, R₁, …, Rₙ]`, instead of the per-step vector plus a `vcat` copy.
@kernel authored_scan_turnover_init(pd, conc_mid::Vector{Float64}, dts::Vector{Float64}) = begin
    kin = pd.baseline * pd.kout
    trajectory = scan(conc_mid, dts;
            init = pd.baseline, include_init = true) do previous, concentration, dt
        c2 = pd.kout * (1 + concentration /
            (pd.theta1 * concentration + pd.theta2))
        steady = kin / c2
        next = (previous - steady) * exp(-c2 * dt) + steady
        (next, next)
    end
    return trajectory
end

@testset "an init-including scan writes [init, outputs...] into one buffer" begin
    pd = (; baseline = 100.0, kout = 0.3, theta1 = 1.2, theta2 = 40.0)
    included = prepare(authored_scan_turnover_init)
    concatenated = prepare(authored_scan_turnover)
    for n in (0, 1, 2, 40)
        conc, dts = abs.(sin.(1:n)) .* 50, fill(0.1, n)
        @test included(pd, conc, dts) == concatenated(pd, conc, dts)
        @test length(included(pd, conc, dts)) == n + 1
        bound = prepare(authored_scan_turnover_init; bound = (; conc_mid = conc, dts))
        @test bound(pd) == concatenated(pd, conc, dts)
    end
    @test included(pd, Float64[], Float64[]) == [pd.baseline]
    @test only(Base.return_types(included,
        Tuple{typeof(pd),Vector{Float64},Vector{Float64}})) == Vector{Float64}
    # Compare each scan with a plain buffer of the SAME length. Allocator
    # rounding can make n + 1 elements cost more than n elements plus 64 bytes
    # (Windows/Julia 1.13 at n = 400), without an extra allocation in the scan.
    # The vcat control should use substantially more memory than the included
    # scan, but its fixed overhead need not equal two separate `similar` calls.
    per_step = prepare(authored_scan_turnover; want = :updated)
    for n in (400, 401, 4096)
        conc, dts = abs.(sin.(1:n)) .* 50, fill(0.1, n)
        included(pd, conc, dts); concatenated(pd, conc, dts); per_step(pd, conc, dts)
        _authored_scan_allocated_function(_authored_scan_output_buffer, conc, n)
        _authored_scan_allocated_function(_authored_scan_output_buffer, conc, n + 1)
        step_buffer = _authored_scan_allocated_function(
            _authored_scan_output_buffer, conc, n)
        trajectory_buffer = _authored_scan_allocated_function(
            _authored_scan_output_buffer, conc, n + 1)
        included_bytes = _authored_scan_allocated(included, pd, conc, dts)
        concatenated_bytes = _authored_scan_allocated(concatenated, pd, conc, dts)
        @test _authored_scan_allocated(per_step, pd, conc, dts) <= step_buffer + 64
        @test included_bytes <= trajectory_buffer + 64
        @test concatenated_bytes >= included_bytes + step_buffer ÷ 2
    end

    # The element type is the seed's and the outputs' promotion, as the vcat's.
    @kernel int_seed_scan(xs) = begin
        cumulative = scan(xs; init = 0, include_init = true) do carry, x
            next = carry + x
            (next, next)
        end
        return cumulative
    end
    seeded = prepare(int_seed_scan)
    @test seeded([0.5, 1.0]) == [0.0, 0.5, 1.5]
    @test seeded([0.5, 1.0]) isa Vector{Float64}
    @test seeded([1, 2]) == [0, 1, 3] && seeded([1, 2]) isa Vector{Int}
    @test seeded(Float64[]) == [0.0] && seeded(Float64[]) isa Vector{Float64}
    @test seeded(Int[]) == [0] && seeded(Int[]) isa Vector{Int}

    # `include_init = false` is the default per-step form.
    @kernel explicit_default_scan(xs) = begin
        cumulative = scan(xs; init = 0.0, include_init = false) do carry, x
            next = carry + x
            (next, next)
        end
        return cumulative
    end
    @test prepare(explicit_default_scan)([1.0, 2.0]) == [1.0, 3.0]

    # A reducing plate over the trajectory sees the seed too (no streaming fusion).
    @kernel included_scan_consumer(xs, offset::Float64) = begin
        cumulative = scan(xs; init = 1.0, include_init = true) do carry, x
            next = carry + x
            (next, next)
        end
        pointwise = plate(cumulative, offset) do x, o
            x + o
        end
        return sum(pointwise)
    end
    @test prepare(included_scan_consumer)([1.0, 2.0], 0.5) == sum([1.0, 2.0, 4.0] .+ 0.5)
    @test prepare(included_scan_consumer)(Float64[], 0.5) == 1.5

    # Position batching runs the scan operation rather than the inlined loop.
    @kernel positioned_included_scan(xs::Vector{Float64}, position::Float64) = begin
        values = scan(xs; init = position, include_init = true) do carry, x
            next = carry + position * x
            (next, next)
        end
        total::Float64 = sum(values)
        return total
    end
    batch = vectorize(positioned_included_scan; batched = :position, want = :total)
    @test batch(Float64[], [1.0, 2.0]) == [1.0, 2.0]
    @test batch([1.0, 2.0], [1.0, 2.0]) == [1.0 + 2.0 + 4.0, 2.0 + 4.0 + 8.0]

    @test_throws "must be the literal `true` or `false`" (@eval @kernel nonliteral_scan(
            xs, flag) = begin
        s = scan(xs; init = 0.0, include_init = flag) do carry, x
            (carry + x, carry + x)
        end
        return s
    end)
    @test_throws "accepts only the `init =`, `include_init =` and `history =` keywords" (
        @eval @kernel unknown_keyword_scan(xs) = begin
        s = scan(xs; init = 0.0, reverse = true) do carry, x
            (carry + x, carry + x)
        end
        return s
    end)
end
@testset "a history scan reads its own earlier outputs" begin
    F = AuthoredScanFixtures
    amounts = [2.0, 0.0, 1.5, 3.0, 1.0]
    plan = F.HistoryLattice([0, 2, 3, 7, 12])     # later lags run past `units`
    units = [exp(-0.3 * (l - 1)) for l in 1:10]
    expected = F._authored_scan_history_reference(amounts, plan, units)
    weights = prepare(F.authored_scan_history)
    # The generator sum folds in the hand loop's order, so the values are bitwise.
    @test weights(amounts, plan, units) == expected
    @test prepare(F.authored_scan_history; want = :total)(amounts, plan, units) ==
        sum(expected)
    @test only(Base.return_types(weights,
        Tuple{Vector{Float64},F.HistoryLattice,Vector{Float64}})) == Vector{Float64}
    # The step reads the result vector itself: nothing is allocated beside it.
    _authored_scan_allocated(weights, amounts, plan, units)
    _authored_scan_allocated(similar, amounts)
    @test _authored_scan_allocated(weights, amounts, plan, units) ==
        _authored_scan_allocated(similar, amounts)
    # The op called outside a generated body (the host lowering) agrees. Its
    # shared operands are the step's captures in first-read order (`units`, then
    # `plan`), before the history fill.
    recipe = only(r for r in weights.plan.recipes
                  if r.op isa ReactiveKernels._AuthoredScanOp)
    @test recipe.op(0, amounts, eachindex(amounts), units, plan, 0.0) == expected

    # No step runs on an empty sequence: an empty vector of the history's type.
    empty = weights(Float64[], F.HistoryLattice(Int[]), units)
    @test empty == Float64[] && empty isa Vector{Float64}
    @test prepare(F.authored_scan_history; want = :total)(
        Float64[], F.HistoryLattice(Int[]), units) === 0.0

    # Entries at and after the current step read the history value.
    xs = [1.0, 2.0, 3.0]
    buffer = fill(-1.0, 3)
    for j in eachindex(xs)
        buffer[j] = xs[j] + sum(buffer)
    end
    @test prepare(F.authored_scan_history_ahead)(xs) == buffer

    # A position batch runs the history scan at every position.
    U = [exp(-0.3 * (l - 1)) * s for l in 1:10, s in (1.0, 0.5, 2.0)]
    batch = vectorize(F.authored_scan_history; batched = :units, want = :weights)
    @test batch(amounts, plan, U) == reduce(hcat,
        [F._authored_scan_history_reference(amounts, plan, U[:, s]) for s in 1:3])
end

@testset "nested generator folds run natively as loops" begin
    F = AuthoredScanFixtures
    W = [sin(a + 2b) / (a + b) for a in 1:4, b in 1:4]
    k = (; W)
    # The `@traceable` nest infers its element type and allocates nothing, with
    # Base's value (on Julia 1.10 the unrewritten nest infers `Any` and boxes).
    @test only(Base.return_types(F._scan_surface, Tuple{typeof(k),Float64,Float64})) ==
        Float64
    _authored_scan_allocated_function(F._scan_surface, k, 0.3, 0.8)
    @test _authored_scan_allocated_function(F._scan_surface, k, 0.3, 0.8) == 0
    @test F._scan_surface(k, 0.3, 0.8) === F._scan_surface_base(k, 0.3, 0.8)

    # A history scan whose step calls it allocates its result vector only.
    amounts = [2.0, 0.0, 1.5, 3.0, 1.0, 0.5, 2.5]
    plan = F.HistoryLattice([0, 2, 3, 7, 12, 13, 18])
    units = [exp(-0.3 * (l - 1)) for l in 1:10]
    weights = prepare(F.authored_scan_history_surface)
    @test weights(amounts, plan, units, k) ==
        F._authored_scan_history_surface_reference(amounts, plan, units, k)
    _authored_scan_allocated(weights, amounts, plan, units, k)
    @test _authored_scan_allocated(weights, amounts, plan, units, k) ==
        _authored_scan_allocated(similar, amounts)

    # The nest written inline in a scan step and in a plate cell.
    xs = collect(range(0.1, 1.4; length = 14))
    expected = [F._scan_surface_base(k, x, x + 0.5) for x in xs]
    for spec in (F.authored_scan_nested_inline, F.authored_plate_nested_inline)
        values = prepare(spec)
        @test values(xs, k) == expected
        _authored_scan_allocated(values, xs, k)
        @test _authored_scan_allocated(values, xs, k) == _authored_scan_allocated(similar, xs)
    end

    # Base's value and type: a filter, an empty range, an `Int` seed.
    @test F._fold_filtered([1.5, -2.0, 0.25], 3) === 1.75
    @test F._fold_filtered([1.5, -2.0, 0.25], 0) === 0
    # Kept as written: a term that assigns, a fold over a tuple, another `sum`.
    @test F._fold_assigning([1.0, 2.0]) === 5.0
    @test F._fold_tuple((1, 2.5)) === 3.5
    @test F.OwnSum.total([1.0, 2.0]) === -1.0

    # A range head resolved to its binding, as `@rkppl` lowering emits `1:n`
    # (`GlobalRef(<model module>, :(:))`), is the same iterator; a resolved
    # head bound to another function keeps Base's `sum`.
    folds(head) = :(sum((x[i] for i = $head(1, n)); init = 0.0))
    generator(ex) = ex isa Expr && (ex.head === :generator || any(generator, ex.args))
    native(ex) = ReactiveKernels._kernel_native_body(ex, F, Set{Symbol}())
    @test generator(folds(GlobalRef(F, :(:))))
    @test !generator(native(folds(GlobalRef(F, :(:)))))
    @test !generator(native(folds(:(:))))
    @test generator(native(folds(GlobalRef(F, :_fold_steps))))
end

@testset "generator folds without init run natively as loops" begin
    F = AuthoredScanFixtures
    # What a call gives: its value and type, or the error it raises.
    outcome(f, args...) = try
        value = f(args...)
        (value, typeof(value))
    catch err
        (typeof(err), sprint(showerror, err))
    end
    x = [1.5, -2.0, 0.25]
    W = [sin(a + 2b) / (a + b) for a in 1:4, b in 1:4]
    # Base's value and type, and Base's answer over no element: an error (a
    # `MethodError` on Julia 1.10, an `ArgumentError` from 1.11) unless the
    # generator is of its own variable, which sums to zero.
    for (rewritten, base, arguments) in (
            (F._fold_bare, F._fold_bare_base, ((x, 3), (x, 1), ([-0.0], 1), (x, 0))),
            (F._fold_bare_filtered, F._fold_bare_filtered_base,
             ((x, 3), ([-1.0, -2.0], 2), (x, 0))),
            (F._fold_bare_identity, F._fold_bare_identity_base, ((4,), (0,))),
            (F._fold_bare_identity_filtered, F._fold_bare_identity_filtered_base,
             ((5, 2), (3, 9), (0, 0))),
            (F._fold_bare_small, F._fold_bare_small_base, ((3,), (1,))),
            (F._fold_bare_count, F._fold_bare_count_base, ((x,),)),
            (F._fold_bare_nested, F._fold_bare_nested_base,
             ((W, 0.3, 0.8), (zeros(0, 2), 0.3, 0.8), (zeros(2, 0), 0.3, 0.8))))
        for args in arguments
            @test outcome(rewritten, args...) === outcome(base, args...)
        end
    end
    @test F._fold_bare(x, 3) === -0.5
    @test first(outcome(F._fold_bare, x, 0)) <: Exception
    @test F._fold_bare_identity(0) === 0
    indices = F.CountingIndices(0)
    @test F._fold_no_matches(indices) === 0
    @test indices.starts == 1
    # The nest infers its element type and allocates nothing.
    @test only(Base.return_types(F._fold_bare_nested,
        Tuple{Matrix{Float64},Float64,Float64})) == Float64
    _authored_scan_allocated_function(F._fold_bare_nested, W, 0.3, 0.8)
    @test _authored_scan_allocated_function(F._fold_bare_nested, W, 0.3, 0.8) == 0

    # Kept as written: several `for` clauses, a term that assigns, a tuple,
    # a range that is not Base's, another reducer.
    @test F._fold_bare_product(2, 3) === 18
    @test F._fold_bare_assigning([1.0, 2.0]) === 5.0
    @test F._fold_bare_tuple((1, 2.5)) === 7.0
    generator(ex) = ex isa Expr && (ex.head === :generator || any(generator, ex.args))
    native(ex) = ReactiveKernels._kernel_native_body(ex, F, Set{Symbol}())
    @test !generator(native(:(sum(x[i] for i in 1:n))))
    @test !generator(native(:(sum(x[i] for i in 1:n if x[i] > 0))))
    @test !generator(native(:(sum(i for i in 1:n))))
    # A nested sum should have one loop per level. Duplicating the term
    # for the first element would double the inner body at every level.
    loops(ex) = ex isa Expr ? (ex.head === :for) + sum(loops, ex.args; init = 0) : 0
    nested = native(:(sum(sum(x[i, j] for i in 1:n) for j in 1:m if j > k)))
    @test !generator(nested)
    @test loops(nested) == 2
    @test generator(native(:(sum(i * j for i in 1:n, j in 1:m))))
    @test generator(native(:(sum((y = x[i]; y * y) for i in eachindex(x)))))
    @test generator(native(:(sum(2v for v in t))))
    @test generator(native(:(sum(x[i] for i in $(GlobalRef(F, :_fold_steps))(1, n)))))
    @test generator(native(:(maximum(x[i] for i in 1:n))))

    # In a scan step and in a plate cell.
    xs = collect(range(0.1, 1.4; length = 14))
    w = [0.5, -0.25, 2.0]
    expected = [x * sum(w[j] * sin(x * j) for j in eachindex(w)) for x in xs]
    for spec in (F.authored_scan_bare_fold, F.authored_plate_bare_fold)
        values = prepare(spec)
        @test values(xs, w) == expected
        _authored_scan_allocated(values, xs, w)
        @test _authored_scan_allocated(values, xs, w) == _authored_scan_allocated(similar, xs)
    end

    # Both the loop and the generator left in a two-dimensional product
    # build without defining a method.
    constructors = ReactiveKernels._KernelConstructors(F)
    built(definition) = (counter = Base.get_world_counter();
        spec = ReactiveKernels._kernel_eval_definition(constructors, definition);
        (spec, Int(Base.get_world_counter() - counter)))
    spec, defined = built(:(generated_fold(x::Vector{Float64}, n::Int) = begin
        total = sum(x[i] * 2 for i in 1:n)
        return total
    end))
    @test defined == 0
    @test prepare(spec)(x, 3) === -0.5
    spec, defined = built(:(generated_scan_fold(xs::Vector{Float64}, w::Vector{Float64}) = begin
        ys::Vector{Float64} = scan(xs; init = 0.0) do carry, x
            value = x * sum(w[j] * sin(x * j) for j in eachindex(w))
            (carry + value, value)
        end
        return ys
    end))
    @test defined == 0
    @test prepare(spec)(xs, w) == expected
    spec, defined = built(:(generated_plate_fold(xs::Vector{Float64}, w::Vector{Float64}) = begin
        ys::Vector{Float64} = plate(xs) do x
            x * sum(w[j] * sin(x * j) for j in eachindex(w))
        end
        return ys
    end))
    @test defined == 0
    @test prepare(spec)(xs, w) == expected
    spec, defined = built(:(generated_product_fold(n::Int, m::Int) = begin
        total = sum(i * j for i in 1:n, j in 1:m)
        return total
    end))
    @test defined == 0
    @test prepare(spec)(2, 3) === 18
end

@testset "history scan contract" begin
    escape = @kernel escape_history(xs::Vector{Float64}) = begin
        ys = scan(xs; init = 0.0, history = 0.0) do carry, x, earlier
            (earlier, x)
        end
        return ys
    end
    # The native history aliases the vector the scan is still writing.
    @test_throws ArgumentError prepare(escape)([1.0, 2.0])
    @test_throws CanonicalIndexError (ReactiveKernels._ScanHistory([1.0])[1] = 2.0)
    # A vector `history =` gives the leading entries: the result is
    # `[leading; outputs]`, and the step reads that whole vector, with entries
    # not written yet at zero.
    leading = @kernel leading_history(xs::Vector{Float64}) = begin
        ys = scan(xs; init = 0.0, history = [1.0, 2.0]) do carry, x, earlier
            (carry, x + sum(earlier))
        end
        return ys
    end
    @test prepare(leading)([0.5, 1.0]) == [1.0, 2.0, 3.5, 7.5]
    @test prepare(leading)(Float64[]) == [1.0, 2.0]
    # refused: a history value is a number or a vector of leading entries
    # (its type fixes the result's element type)
    nonnumber = @kernel nonnumber_history(xs::Vector{Float64}) = begin
        ys = scan(xs; init = 0.0, history = "zero") do carry, x, earlier
            (carry, x)
        end
        return ys
    end
    @test_throws ArgumentError prepare(nonnumber)([1.0])
    # Outputs are stored as the history value's type.
    converted = @kernel converted_history(xs::Vector{Float64}) = begin
        ys = scan(xs; init = 0, history = 0.0) do carry, x, earlier
            (carry + 1, carry + 1)
        end
        return ys
    end
    @test prepare(converted)([5.0, 6.0]) == [1.0, 2.0]
    @test prepare(converted)([5.0, 6.0]) isa Vector{Float64}

    # The history is the do-block's last argument, after the shared operands.
    @test_throws ArgumentError macroexpand(@__MODULE__, quote
        @kernel missing_history(xs::Vector{Float64}) = begin
            ys = scan(xs; init = 0.0, history = 0.0) do carry, x
                (carry, x)
            end
            return ys
        end
    end)
    @test_throws ArgumentError macroexpand(@__MODULE__, quote
        @kernel twice_history(xs::Vector{Float64}) = begin
            ys = scan(xs; init = 0.0, history = 0.0, history = 1.0) do carry, x, earlier
                (carry, x)
            end
            return ys
        end
    end)
    @test_throws ArgumentError macroexpand(@__MODULE__, quote
        @kernel history_with_init(xs::Vector{Float64}) = begin
            ys = scan(xs; init = 0.0, include_init = true, history = 0.0) do carry, x, earlier
                (carry, x)
            end
            return ys
        end
    end)
    @test_throws ArgumentError macroexpand(@__MODULE__, quote
        @kernel unknown_keyword(xs::Vector{Float64}) = begin
            ys = scan(xs; init = 0.0, buffer = 0.0) do carry, x, earlier
                (carry, x)
            end
            return ys
        end
    end)
end

@testset "a scan shares host structs by Ref" begin
    F = AuthoredScanFixtures
    xs = [1.0, 2.0, 3.0]
    plan, cfg = F.HistoryLattice([1, 5, 9]), (; W = [2.0 0.0; 0.0 3.0], m = 2)
    expected = cumsum([xs[j] * plan.shifts[j] + 5.0 * xs[j] for j in eachindex(xs)])
    @test prepare(F.authored_scan_host_shared)(xs, plan, cfg) == expected
end

# A module global that a kernel-local below shadows: the step must read the
# kernel-local, as a Julia closure would, never this binding.
const _scan_captured_shadowed = [100.0]

@testset "a scan step captures enclosing names whole, as a closure does" begin
    # An enclosing name the step reads without passing it enters whole as one
    # more shared (atomic) operand, like an explicit `Ref(name)` (snag
    # rk-plate-body-ca-091ef037). Only the explicit non-`Ref` positionals are
    # iterated.
    @kernel _scan_captured_ports(xs, w, v) = begin
        out = scan(xs; init = 0.0) do carry, x
            next = carry + x * w + v[1] + length(v)
            (next, next)
        end
        return out
    end
    @kernel _scan_captured_derived(xs, a) = begin
        _scan_captured_shadowed = a .* 2.0
        out = scan(xs; init = 0.0) do carry, x
            next = carry + x * _scan_captured_shadowed[1] + a[2]
            (next, next)
        end
        return out
    end
    @kernel _scan_captured_history(xs, w) = begin
        out = scan(xs; init = 0.0, history = 0.0) do carry, x, h
            next = carry + x * w
            (next, next)
        end
        return out
    end
    @kernel _scan_captured_in_plate(groups, w) = begin
        totals = plate(groups) do g
            trajectory = scan(g; init = 0.0) do carry, x
                next = carry + x * w[1]
                (next, next)
            end
            sum(trajectory)
        end
        return totals
    end

    xs = [1.0, 2.0, 3.0]
    @test prepare(_scan_captured_ports)(xs, 2.0, [0.5, 9.0]) ==
          cumsum(xs .* 2.0 .+ 0.5 .+ 2)
    scans = [r.op for r in plan(_scan_captured_ports).recipes
             if r.op isa ReactiveKernels._AuthoredScanOp]
    # Arguments: the carry seed, `xs`, then the captures `w` and `v`.
    @test typeof(only(scans)).parameters[2] == (1, 3, 4)
    @test prepare(_scan_captured_derived)(xs, [1.0, 1.0]) ==
          cumsum(xs .* 2.0 .+ 1.0)
    @test prepare(_scan_captured_history)(xs, 2.0) == cumsum(xs .* 2.0)
    @test prepare(_scan_captured_in_plate)([[1.0, 2.0], [2.0]], [2.0, 9.0]) ==
          [sum(cumsum([1.0, 2.0] .* 2.0)), sum(cumsum([2.0] .* 2.0))]
end

# An inline statement's locals carry the authored names (`#p_α#op1`), and
# embedding a scan step renumbers them: a name that ends in a multibyte
# character splits at a character boundary (snag `inline-shifted-l-b520877e`).
@testset "authored scan step over non-ASCII names" begin
    @kernel _scan_unicode_ports(xs, ws, c_γ) = begin
        out = scan(xs, ws; init = 0.0) do carry, p_α, p_β
            next = p_β * carry + p_α * c_γ
            (next, next)
        end
        return out
    end
    @test prepare(_scan_unicode_ports)([1.0, 2.0, 3.0], [0.5, 0.5, 0.5], 2.0) ==
          [2.0, 5.0, 8.5]
    @test ReactiveKernels._inline_local_index(Symbol("#p_α#op1")) == 1
    @test ReactiveKernels._inline_shifted_local(Symbol("#p_α#op1"), 2) ===
          Symbol("#p_α#op3")
end

@testset "a scan peels its first step only when that step changes the types" begin
    unpeeled = ReactiveKernels._scan_unpeeled
    @test unpeeled(Float64, Float64, 0.0)
    @test !unpeeled(Float64, Float64, 0)          # an Int seed becomes a Float64 carry
    @test !unpeeled(Float64, Real, 0.0)           # no concrete output type
    @test !unpeeled(Any, Float64, 0.0)            # the carry is not inferred
    nt = (; previous = 0.0, error = 0.0)
    @test unpeeled(typeof(nt), Float64, nt)

    # The host scan loop decides from the types inference gives the step.
    step(c, x) = (c + x, float(c))
    @test ReactiveKernels._scan_step_types(step, Float64, Float64) == (Float64, Float64)
    @test ReactiveKernels._scan_step_types(step, Int, Float64) == (Float64, Float64)
    xs = [1.0, 2.0, 3.0]
    for seed in (0.0, 0)                          # unpeeled, then peeled
        @test ReactiveKernels._scan_loop(step, seed, (xs,), ()) == [0.0, 1.0, 3.0]
        @test ReactiveKernels._scan_loop(step, seed, (xs,), (), Val(true)) ==
            [0.0, 0.0, 1.0, 3.0]
        @test ReactiveKernels._scan_loop(step, seed, (Float64[],), ()) == Float64[]
        @test ReactiveKernels._scan_loop(step, seed, (Float64[],), (), Val(true)) == [0.0]
        history_step(c, x, h) = (c + x, c + x)
        @test ReactiveKernels._scan_history_loop(history_step, seed, 0.0, (xs,), ()) ==
            [1.0, 3.0, 6.0]
    end

    # Generated code carries the same decision; both arms give the reference.
    q = [0.2, 0.7, -0.3]
    k = prepare(authored_scan_arma; want = :errors)
    @test occursin("_scan_unpeeled", string(code_expr(k)))
    for series in (Float64[], [0.5], sin.(1:9))
        @test k(q, series) ≈ _authored_scan_reference(q, series)
    end
    @kernel retyped_carry_scan(xs) = begin
        running = scan(xs; init = 0) do carry, x
            next = carry + x
            (next, 2next)
        end
        return running
    end
    retyped = prepare(retyped_carry_scan)
    @test retyped([0.5, 1.0, 2.0]) == [1.0, 3.0, 7.0]
    @test retyped([1, 2, 3]) == [2, 6, 12]
    @test only(Base.return_types(retyped, Tuple{Vector{Float64}})) == Vector{Float64}
    @test only(Base.return_types(k, Tuple{Vector{Float64},Vector{Float64}})) ==
        Vector{Float64}
end

# A step's typed local is a Julia typed local: it converts, and the result has
# the type it gives, for every reader and for a sequence without elements.
@kernel _typed_step_whole(xs, start) = begin
    out = scan(xs; init = start) do carry, x
        moved::Float64 = carry + x
        (moved, moved)
    end
    return out
end
@kernel _typed_step_seeded(xs, start) = begin
    out = scan(xs; init = start, include_init = true) do carry, x
        moved::Float64 = carry + x
        (moved, moved)
    end
    return out
end
@kernel _typed_step_last(xs, start) = begin
    out = scan(xs; init = start) do carry, x
        moved::Float64 = carry + x
        (moved, moved)
    end
    return out[end]
end
@kernel _typed_step_slice(xs, start) = begin
    out = scan(xs; init = start) do carry, x
        moved::Float64 = carry + x
        (moved, moved)
    end
    return out[2:3]
end
@kernel _typed_step_int(xs, start) = begin
    out = scan(xs; init = start) do carry, x
        moved::Int = carry + x
        (moved, moved)
    end
    return out
end
# The carry keeps the undeclared type; only the output is declared.
@kernel _typed_step_output(xs, start) = begin
    out = scan(xs; init = start) do carry, x
        single::Float32 = (carry + x) / 3
        (carry + x, single)
    end
    return out
end
@kernel _typed_step_tuple(xs, start) = begin
    out = scan(xs; init = start) do carry, x
        a::Float64, b::Int = carry + x, 2.0x
        (b, (; a, b))
    end
    return out
end

# A plate that reads the scan runs in its loop when only the plate's sum is
# read. Its cell's typed locals convert there too, those that read only a
# shared operand included.
@kernel _typed_consumer(xs, s) = begin
    out = scan(xs; init = 0) do carry, x
        (carry + x, carry + x)
    end
    cells = plate(out, Ref(s)) do o, s
        third::Float32 = s / 3
        cell::Float64 = o * third
        cell
    end
    total = sum(cells)
    return total
end
_typed_consumer_reference(xs, s) =
    sum(Float64(o * Float32(s / 3)) for o in cumsum(xs); init = 0.0)

@testset "typed locals of a scan step fix the result's element type" begin
    identical(a, b) = typeof(a) === typeof(b) && isequal(a, b)
    whole, seeded = prepare(_typed_step_whole), prepare(_typed_step_seeded)
    @test identical(whole([1, 2, 3], 3), [4.0, 6.0, 9.0])
    @test identical(whole(Int[], 3), Float64[])
    @test identical(seeded([1, 2, 3], 3), [3.0, 4.0, 6.0, 9.0])
    @test identical(seeded(Int[], 3), [3.0])
    @test identical(prepare(_typed_step_last)([1, 2, 3], 3), 9.0)
    slice = prepare(_typed_step_slice)
    @test identical(slice([1, 2, 3], 3), [6.0, 9.0])
    @test_throws BoundsError slice(Int[], 3)

    narrowed = prepare(_typed_step_int)
    @test identical(narrowed([1.0, 2.0], 3.0), [4, 6])
    @test identical(narrowed(Float64[], 3.0), Int[])
    @test_throws InexactError narrowed([0.5], 3.0)

    output = prepare(_typed_step_output)
    @test identical(output([1.0, 2.0], 3.0), Float32[4 / 3, 6 / 3])
    @test identical(prepare(_typed_step_tuple)([1, 2], 0),
                    [(a = 1.0, b = 2), (a = 4.0, b = 4)])

    # The first step changes the carry's type, and inference still finds the result's.
    @test only(Base.return_types(whole, Tuple{Vector{Int},Int})) == Vector{Float64}
    @test only(Base.return_types(narrowed, Tuple{Vector{Float64},Float64})) == Vector{Int}
end

@testset "a plate fused with its scan converts its cell's typed locals" begin
    k = prepare(_typed_consumer)
    @test occursin("scan_cell", string(code_expr(k)))
    for xs in ([1, 2, 3], [4], Int[]), s in (1.0, 0.1)
        @test k(xs, s) === _typed_consumer_reference(xs, s)
    end
end
