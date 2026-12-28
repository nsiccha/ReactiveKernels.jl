using ReactiveKernels
using Test

function _compiled_state_allocations(state, source, wanted)
    get!(state, wanted)
    touch!(state, source)
    get!(state, wanted)
    touch_allocations = @allocated touch!(state, source)
    recompute_allocations = @allocated get!(state, wanted)
    cached_allocations = @allocated get!(state, wanted)
    (; touch_allocations, recompute_allocations, cached_allocations)
end

@testset "compiled reactive KernelSpec boundary" begin
    calls = Ref(0)
    spec = @kernel begin
        source::Vector{Float64}
        total::Float64 = begin
            calls[] += 1
            sum(source)
        end
        return (total,)
    end

    program = prepare_reactive(spec)
    state = program([1.0, 2.0])
    source = statevalue(program, spec.source)
    total = statevalue(program, spec.total)
    @test get!(state, total) == 3.0
    @test calls[] == 1
    mutate!(state, source) do value
        value[1] = 4.0
    end
    @test get!(state, total) == 6.0
    @test calls[] == 2

    by_symbol = prepare_reactive(spec; have = :source, want = :total)
    @test get!(by_symbol([3.0]), statevalue(by_symbol, spec.total)) == 3.0
    @test_throws KeyError prepare_reactive(spec; have = :missing)
end

@testset "compiled reactive state" begin
    graph = Graph()
    position = value!(graph, :position, Vector{Float64})
    momentum = value!(graph, :momentum, Vector{Float64})
    potential = value!(graph, :potential, Float64)
    gradient = value!(graph, :gradient, Vector{Float64})
    velocity = value!(graph, :velocity, Vector{Float64})
    hamiltonian = value!(graph, :hamiltonian, Float64)

    calls = (geometry = Ref(0), momentum = Ref(0), hamiltonian = Ref(0))
    add!(
        graph,
        position => (potential, gradient),
        q -> begin
            calls.geometry[] += 1
            (sum(abs2, q) / 2, copy(q))
        end,
    )
    add!(graph, momentum => velocity, p -> begin
        calls.momentum[] += 1
        copy(p)
    end)
    add!(graph, (potential, momentum) => hamiltonian, (u, p) -> begin
        calls.hamiltonian[] += 1
        u + sum(abs2, p) / 2
    end)

    program = prepare_reactive(
        graph;
        have = (position, momentum),
        want = (potential, gradient, velocity, hamiltonian),
    )
    state = program([1.0, 2.0], [0.5, -0.25])
    q = statevalue(program, position)
    p = statevalue(program, momentum)
    u = statevalue(program, potential)
    grad = statevalue(program, gradient)
    vel = statevalue(program, velocity)
    ham = statevalue(program, hamiltonian)

    @test inputs(program) == (position, momentum)
    @test outputs(program) == (potential, gradient, velocity, hamiltonian)
    @test map(ref -> ref[], calls) == (geometry = 0, momentum = 0, hamiltonian = 0)
    @test get!(state, u) == 2.5
    @test get!(state, grad) == [1.0, 2.0]
    @test get!(state, vel) == [0.5, -0.25]
    @test get!(state, ham) == 2.65625
    @test @inferred(get!(state, ham)) == 2.65625
    initial_calls = map(ref -> ref[], calls)

    # Momentum mutation retains position geometry but invalidates momentum and
    # Hamiltonian descendants.
    mutate!(state, p) do momentum_value
        momentum_value .*= 2
    end
    @test get!(state, grad) == [1.0, 2.0]
    @test calls.geometry[] == initial_calls.geometry
    @test get!(state, vel) == [1.0, -0.5]
    @test get!(state, ham) == 3.125
    @test calls.momentum[] == initial_calls.momentum + 1
    @test calls.hamiltonian[] == initial_calls.hamiltonian + 1

    # Position mutation invalidates its geometry and the Hamiltonian while the
    # momentum-only velocity stays valid.
    set!(state, q, [2.0, 0.0])
    @test get!(state, vel) == [1.0, -0.5]
    @test calls.momentum[] == initial_calls.momentum + 1
    @test get!(state, ham) == 2.625
    @test get!(state, grad) == [2.0, 0.0]
    @test calls.geometry[] == initial_calls.geometry + 1

    @test occursin("__valid__", string(code_expr(program, ham)))
    receipt = _compiled_state_allocations(state, p, ham)
    @test receipt.touch_allocations == 0
    @test receipt.cached_allocations == 0
    # Scalar recipe orchestration adds no allocation; the selected operations
    # in this path allocate nothing either.
    @test receipt.recompute_allocations == 0

    copied = copy(state)
    mutate!(copied, q) do position_value
        position_value .+= 1
    end
    @test get!(copied, q) != get!(state, q)
    copyto!(copied, state)
    @test get!(copied, q) == get!(state, q)
    @test get!(copied, ham) == get!(state, ham)

    @test_throws ArgumentError touch!(state, grad)
    @test_throws ArgumentError set!(state, grad, zeros(2))
    derived_callback_called = Ref(false)
    @test_throws ArgumentError mutate!(state, grad) do gradient_value
        derived_callback_called[] = true
        gradient_value .= 0
    end
    @test !derived_callback_called[]
    @test get!(state, grad) == [2.0, 0.0]
    @test_throws ArgumentError freeze!(state, q)
    @test all(!, state.frozen)
    @test_throws ArgumentError checkpoint(state, (q,))
end

@testset "compiled reactive fresh and partial state copies" begin
    graph = Graph()
    source = value!(graph, :source, Vector{Float64})
    doubled = value!(graph, :doubled, Vector{Float64})
    total = value!(graph, :total, Float64)
    add!(graph, source => doubled, x -> 2 .* x)
    add!(graph, source => total, sum)
    program = prepare_reactive(
        graph; have = (source,), want = (doubled, total),
    )
    source_state = statevalue(program, source)
    doubled_state = statevalue(program, doubled)
    total_state = statevalue(program, total)

    fresh = program([1.0, 2.0])
    fresh_copy = copy(fresh)
    @test get!(fresh_copy, doubled_state) == [2.0, 4.0]
    mutate!(fresh_copy, source_state) do x
        x[1] = 10.0
    end
    @test get!(fresh_copy, source_state) == [10.0, 2.0]
    @test get!(fresh, source_state) == [1.0, 2.0]

    partial = program([3.0, 4.0])
    @test get!(partial, doubled_state) == [6.0, 8.0]
    partial_copy = copy(partial)
    @test get!(partial_copy, doubled_state) == [6.0, 8.0]
    @test get!(partial_copy, total_state) == 7.0

    destination = program([0.0])
    copyto!(destination, partial)
    @test get!(destination, doubled_state) == [6.0, 8.0]
    @test get!(destination, total_state) == 7.0
    mutate!(destination, source_state) do x
        resize!(x, 3)
        x .= (1.0, 2.0, 3.0)
    end
    get!(destination, doubled_state)
    copyto!(destination, partial)
    @test get!(destination, doubled_state) == [6.0, 8.0]

    # Handles carry an identity token in addition to their literal slot, so a
    # same-graph program and a forged out-of-range handle fail uniformly before
    # any tuple or validity-mask indexing.
    other_program = prepare_reactive(
        graph; have = (source,), want = (doubled, total),
    )
    foreign_same_graph = statevalue(other_program, total)
    forged = ReactiveValue{99,Float64}(program.token, graph, total)
    @test_throws ArgumentError get!(partial, foreign_same_graph)
    @test_throws ArgumentError checkpoint(partial, (foreign_same_graph,))
    @test_throws ArgumentError code_expr(program, foreign_same_graph)
    @test_throws ArgumentError checkpoint(partial, (forged,))
    @test_throws ArgumentError code_expr(program, forged)

    foreign_graph = Graph()
    foreign_source = value!(foreign_graph, :source, Vector{Float64})
    foreign_total = value!(foreign_graph, :total, Float64)
    add!(foreign_graph, foreign_source => foreign_total, sum)
    foreign_program = prepare_reactive(
        foreign_graph; have = (foreign_source,), want = (foreign_total,),
    )
    foreign_handle = statevalue(foreign_program, foreign_total)
    @test_throws ArgumentError checkpoint(partial, (foreign_handle,))
    @test_throws ArgumentError code_expr(program, foreign_handle)

    stale = program([1.0])
    stale_handle = statevalue(program, total)
    value!(graph, :late_graph_change, Float64)
    @test_throws ArgumentError get!(stale, stale_handle)
    @test_throws ArgumentError copy(stale)
    @test_throws ArgumentError code_expr(program, stale_handle)
end

@testset "compiled reactive state preserves planner/lowering contracts" begin
    graph = Graph()
    position = value!(graph, :position, Float64)
    supplied_potential = value!(graph, :supplied_potential, Float64)
    gradient = value!(graph, :gradient, Float64)
    hamiltonian = value!(graph, :hamiltonian, Float64)
    oracle_calls = Ref(0)
    add!(graph, position => (supplied_potential, gradient), q -> begin
        oracle_calls[] += 1
        (100q, 2q)
    end)
    add!(graph, (supplied_potential, gradient) => hamiltonian, +)

    program = prepare_reactive(
        graph;
        have = (position, supplied_potential),
        want = (gradient, hamiltonian),
    )
    state = program(3.0, 7.0)
    q = statevalue(program, position)
    potential = statevalue(program, supplied_potential)
    grad = statevalue(program, gradient)
    ham = statevalue(program, hamiltonian)

    # The selected multi-output oracle must run for its missing gradient while
    # its collateral potential output is discarded at the authoritative HAVE
    # boundary, exactly as in straight-line lowering.
    @test get!(state, ham) == 13.0
    @test get!(state, potential) == 7.0
    @test oracle_calls[] == 1
    set!(state, potential, 11.0)
    @test get!(state, ham) == 17.0
    @test oracle_calls[] == 1
    set!(state, q, 4.0)
    @test get!(state, grad) == 8.0
    @test get!(state, potential) == 11.0
    @test get!(state, ham) == 19.0
    @test oracle_calls[] == 2

    # A mutation which throws may have partially changed its object. The
    # transaction still invalidates descendants before propagating the error.
    array_graph = Graph()
    source = value!(array_graph, :source, Vector{Float64})
    total = value!(array_graph, :total, Float64)
    total_calls = Ref(0)
    add!(array_graph, source => total, x -> (total_calls[] += 1; sum(x)))
    array_program = prepare_reactive(
        array_graph; have = (source,), want = (total,),
    )
    array_state = array_program([1.0, 2.0])
    source_state = statevalue(array_program, source)
    total_state = statevalue(array_program, total)
    @test get!(array_state, total_state) == 3.0
    @test_throws ErrorException mutate!(array_state, source_state) do x
        x[1] = 10.0
        error("after mutation")
    end
    @test get!(array_state, total_state) == 12.0
    @test total_calls[] == 2

    # Effectful recipes with the same structural key remain distinct and are
    # never admitted into the prepared pure state program.
    effect_graph = Graph()
    x = value!(effect_graph, :x, Float64)
    pure = value!(effect_graph, :pure, Float64)
    effect = value!(effect_graph, :effect, Float64)
    effects = Ref(0)
    add!(effect_graph, x => effect,
         v -> (effects[] += 1; v + 10);
         cse_key = :same, effectful = true)
    add!(effect_graph, x => pure, v -> v + 1; cse_key = :same)
    @test canon_id(effect_graph, pure.id) != canon_id(effect_graph, effect.id)
    pure_program = prepare_reactive(
        effect_graph; have = (x,), want = (pure,),
    )
    @test get!(pure_program(1.0), statevalue(pure_program, pure)) == 2.0
    @test effects[] == 0
    @test_throws PlanningError prepare_reactive(
        effect_graph; have = (x,), want = (effect,),
    )
end

@testset "compiled reactive freeze and checkpoint cut points" begin
    graph = Graph()
    raw = value!(graph, :raw, Float64)
    location = value!(graph, :location, Float64)
    centered = value!(graph, :centered, Float64)
    calls = (location = Ref(0), centered = Ref(0))
    add!(graph, raw => location, x -> (calls.location[] += 1; x / 2))
    add!(graph, (raw, location) => centered,
         (x, loc) -> (calls.centered[] += 1; x - loc))

    program = prepare_reactive(
        graph; have = (raw,), want = (location, centered),
    )
    state = program(10.0)
    raw_state = statevalue(program, raw)
    location_state = statevalue(program, location)
    centered_state = statevalue(program, centered)
    freeze!(state, location_state)
    saved = checkpoint(state, (location_state,))

    set!(state, raw_state, 20.0)
    @test get!(state, location_state) == 5.0
    @test get!(state, centered_state) == 15.0
    @test calls.location[] == 1

    unfreeze!(state, location_state)
    @test get!(state, centered_state) == 10.0
    @test calls.location[] == 2

    replay = program(40.0; frozen = saved)
    @test get!(replay, location_state) == 5.0
    @test get!(replay, centered_state) == 35.0
end

@testset "copy_group! grouped HAVE-boundary copy" begin
    # Two-particle graph: sources a_pos, b_pos, r_pos, t_pos (Vector) and a
    # scalar source s_flag; derived a_cost, b_cost, r_cost, delta = a_cost-b_cost.
    calls = (a = Ref(0), b = Ref(0), r = Ref(0), delta = Ref(0))
    graph = Graph()
    a_pos = value!(graph, :a_pos, Vector{Float64})
    b_pos = value!(graph, :b_pos, Vector{Float64})
    r_pos = value!(graph, :r_pos, Vector{Float64})
    t_pos = value!(graph, :t_pos, Vector{Float64})
    a_cost = value!(graph, :a_cost, Float64)
    b_cost = value!(graph, :b_cost, Float64)
    r_cost = value!(graph, :r_cost, Float64)
    delta = value!(graph, :delta, Float64)
    add!(graph, a_pos => a_cost, x -> (calls.a[] += 1; sum(abs2, x)))
    add!(graph, b_pos => b_cost, x -> (calls.b[] += 1; sum(abs2, x)))
    add!(graph, r_pos => r_cost, x -> (calls.r[] += 1; sum(abs2, x)))
    add!(graph, (a_cost, b_cost) => delta,
         (a, b) -> (calls.delta[] += 1; a - b))

    program = prepare_reactive(graph;
        have = (a_pos, b_pos, r_pos, t_pos),
        want = (a_cost, b_cost, r_cost, delta))
    A = [1.0, 0.0]; B = [0.0, 2.0]; R = [3.0, 4.0]
    state = program(copy(A), copy(B), copy(R), zeros(2))
    ha = statevalue(program, a_pos); hb = statevalue(program, b_pos)
    hr = statevalue(program, r_pos); ht = statevalue(program, t_pos)
    hac = statevalue(program, a_cost); hbc = statevalue(program, b_cost)
    hd = statevalue(program, delta)

    @test get!(state, hd) == 1.0 - 4.0
    @test (calls.a[], calls.b[], calls.delta[]) == (1, 1, 1)

    # multi-subscriber / two-particle: touching b invalidates only {b_cost, delta}
    set!(state, hb, [1.0, 1.0])
    @test get!(state, hd) == 1.0 - 2.0
    @test calls.a[] == 1              # a_cost NOT recomputed
    @test (calls.b[], calls.delta[]) == (2, 2)

    # copy_group! array group a_pos <- r_pos: in-place, invalidates a_cost + delta
    copy_group!(state, (ha,), (hr,))
    @test get!(state, hac) == sum(abs2, R)
    @test get!(state, hd) == sum(abs2, R) - 2.0
    @test calls.a[] == 2

    # 0-alloc for a homogeneous array group, measured behind a function barrier
    # so global-scope boxing does not contaminate the allocation count.
    _cg_alloc(st, dh, sh) = (copy_group!(st, dh, sh); @allocated copy_group!(st, dh, sh))
    @test _cg_alloc(state, (ha,), (hr,)) == 0

    # swap via temp: a <-> b (multi-slot group in one call also exercised)
    a_before = get!(state, hac); b_before = get!(state, hbc)
    copy_group!(state, (ht,), (ha,))
    copy_group!(state, (ha,), (hb,))
    copy_group!(state, (hb,), (ht,))
    @test get!(state, hac) == b_before
    @test get!(state, hbc) == a_before

    # copy / detached copy: mutating the original must not touch the copy
    snapshot = copy(state)
    hd_val = get!(snapshot, hd)
    set!(state, ha, [9.0, 9.0])
    @test get!(state, hac) == sum(abs2, [9.0, 9.0])
    @test get!(snapshot, hd) == hd_val          # copy independent
    @test snapshot.program === state.program     # program shared (no cloned deps)

    # destinations must be HAVE sources
    @test_throws ArgumentError copy_group!(state, (hac,), (hr,))
    @test_throws DimensionMismatch copy_group!(state, (ha, hb), (hr,))
end

@testset "copy_group! multi-slot, mixed scalar/array, aliasing" begin
    graph = Graph()
    v1 = value!(graph, :v1, Vector{Float64})
    v2 = value!(graph, :v2, Vector{Float64})
    vt = value!(graph, :vt, Vector{Float64})   # spare temp group for swap-via-temp
    s1 = value!(graph, :s1, Float64)
    s2 = value!(graph, :s2, Float64)
    total = value!(graph, :total, Float64)
    # vt is a consumed dependency (so it owns a slot) but does not affect total.
    add!(graph, (v1, v2, vt, s1, s2) => total,
         (a, b, _t, c, d) -> sum(a) + sum(b) + c + d)
    program = prepare_reactive(graph; have = (v1, v2, vt, s1, s2), want = (total,))
    state = program([1.0], [2.0], [0.0], 10.0, 20.0)
    hv1 = statevalue(program, v1); hv2 = statevalue(program, v2)
    hvt = statevalue(program, vt)
    hs1 = statevalue(program, s1); hs2 = statevalue(program, s2)
    htot = statevalue(program, total)
    @test get!(state, htot) == 1.0 + 2.0 + 10.0 + 20.0

    # genuine TWO-slot array group in a single call
    set!(state, hv1, [7.0]); set!(state, hv2, [9.0])
    copy_group!(state, (hv1, hv2), (hv2, hv1))  # aliasing: NOT a swap (order-dependent)
    @test get!(state, hv1) == [9.0]             # v2 copied into v1 first
    @test get!(state, hv2) == [9.0]             # then v1 (already 9) into v2

    # correct swap via a temporary group, entirely through copy_group! (t<-a, a<-b,
    # b<-t) — the allocation-free idiom the sampler uses for endpoint/proposal swaps.
    set!(state, hv1, [7.0]); set!(state, hv2, [9.0])
    function _swap_via_temp!(st, a, b, t)
        copy_group!(st, (t,), (a,))
        copy_group!(st, (a,), (b,))
        copy_group!(st, (b,), (t,))
    end
    _swap_via_temp!(state, hv1, hv2, hvt)          # warmup for the alloc measure
    set!(state, hv1, [7.0]); set!(state, hv2, [9.0])
    _swap_via_temp!(state, hv1, hv2, hvt)
    @test get!(state, hv1) == [9.0]                # a now holds original b
    @test get!(state, hv2) == [7.0]                # b now holds original a
    _swap_alloc(st, a, b, t) = @allocated _swap_via_temp!(st, a, b, t)
    @test _swap_alloc(state, hv1, hv2, hvt) == 0    # three-call swap is 0 B

    # MIXED scalar + array group in one call: array in-place, scalar set!
    set!(state, hv1, [1.0]); set!(state, hs1, 100.0)
    copy_group!(state, (hv1, hs1), (hv2, hs2))  # (array, scalar) <- (array, scalar)
    @test get!(state, hv1) == get!(state, hv2)
    @test get!(state, hs1) == get!(state, hs2)
    @test get!(state, htot) == 2*sum(get!(state,hv2)) + 2*get!(state,hs2)

    # type stability of the grouped copy
    @test (@inferred copy_group!(state, (hv1, hs1), (hv2, hs2))) === state

    # 0-alloc for a genuine two-slot homogeneous array group (function barrier)
    _cg2(st, dh, sh) = (copy_group!(st, dh, sh); @allocated copy_group!(st, dh, sh))
    @test _cg2(state, (hv1, hv2), (hv2, hv2)) == 0
end

@testset "assign! direct-slot override (internal facade primitive)" begin
    graph = Graph()
    a = value!(graph, :a, Float64)
    b = value!(graph, :b, Float64)
    c = value!(graph, :c, Float64)
    bcalls = Ref(0)
    add!(graph, a => b, x -> (bcalls[] += 1; x + 10))
    add!(graph, b => c, x -> x * 2)
    program = prepare_reactive(graph; have = (a,), want = (b, c))
    st = program(5.0)
    ha = statevalue(program, a); hb = statevalue(program, b); hc = statevalue(program, c)
    @test get!(st, hb) == 15.0 && get!(st, hc) == 30.0
    @test bcalls[] == 1

    # override a DERIVED slot: get! returns it with no recompute; downstream recomputes
    ReactiveKernels.assign!(st, hb, 100.0)
    @test get!(st, hb) == 100.0
    @test bcalls[] == 1                     # recipe NOT re-run for the override
    @test get!(st, hc) == 200.0             # downstream recomputed from the override

    # a later true-upstream change invalidates the override -> recompute from recipe
    set!(st, ha, 7.0)
    @test get!(st, hb) == 17.0
    @test bcalls[] == 2
    @test get!(st, hc) == 34.0

    # on a HAVE source assign! == set!
    ReactiveKernels.assign!(st, ha, 1.0)
    @test get!(st, hb) == 11.0

    # a frozen slot is rejected; frozen bit is never changed
    freeze!(st, hb)
    @test_throws ArgumentError ReactiveKernels.assign!(st, hb, 0.0)
    @test st.frozen[ReactiveKernels._slot_index(hb)]
    unfreeze!(st, hb)

    # in-place form on an array derived slot, buffer reused
    g2 = Graph()
    s = value!(g2, :s, Vector{Float64}); d = value!(g2, :d, Vector{Float64})
    add!(g2, s => d, x -> 2 .* x)
    p2 = prepare_reactive(g2; have = (s,), want = (d,))
    st2 = p2([1.0, 2.0]); hd = statevalue(p2, d)
    @test get!(st2, hd) == [2.0, 4.0]
    buf0 = get!(st2, hd)
    ReactiveKernels.assign!(st2, hd) do buf
        buf .= 99.0
    end
    @test get!(st2, hd) == [99.0, 99.0]
    @test get!(st2, hd) === buf0            # reused the same buffer
end

# A plate, a plate cell and a scan in a compiled reactive state run the loop
# `prepare` emits for them, not their operations' fallback calls, which ran
# each cell through the scalar kernel's call and allocated per cell: one
# `plate_cell` read cost 3.6 µs and 74 allocations against `prepare`'s 6 ns
# (snag `compiledreactive-566bf27c`).
@kernel _reactive_native_hier(theta::Vector{Float64}, y::Vector{Vector{Float64}},
                              mu::Float64, tau::Float64, j::Int) = begin
    dens::Vector{Float64} = plate(theta, y) do t, yj
        v::Float64 = -0.5 * ((t - mu) / tau)^2 - log(tau) -
            0.5 * sum(x -> abs2(x - t), yj)
        v
    end
    total::Float64 = sum(dens)
    return total
end

@kernel _reactive_native_scan(xs::Vector{Float64}) = begin
    cumulative = scan(xs; init = 0.0) do carry, x
        next = carry + x
        (next, next)
    end
    last_value = cumulative[end]
    return last_value
end

function _reactive_cell_read_allocations(state, index, cell)
    set!(state, index, 2)
    get!(state, cell)
    @allocated begin
        set!(state, index, 3)
        get!(state, cell)
    end
end

@testset "compiled reactive plates, cells and scans run prepare's native loop" begin
    theta = [0.0, 1.0, -0.5, 0.4]
    y = [[0.1, -0.4, 0.3], [1.2, 0.8, 1.1], [-0.5, -0.2, -0.9], [0.4, 0.6, 0.2]]
    spec = plate_cell(_reactive_native_hier, :dens; index = :j)
    have = (:theta, :y, :mu, :tau, :j)
    program = prepare_reactive(spec; have, want = (:dens_cell, :total))
    @test typeof(program) === typeof(prepare_reactive(spec; have, want = (:dens_cell, :total)))
    # The plate and the cell each run a prepared one-recipe program.
    ops = first(program.getters).callables
    @test count(op -> op isa ReactiveKernels.PreparedKernel, ops) == 2
    @test !any(op -> op isa ReactiveKernels._LoweredOnlyOp, ops)

    dens_kernel = prepare(spec; have, want = :dens)
    cell_kernel = prepare(spec; have, want = :dens_cell)
    state = program(copy(theta), y, 0.2, 1.3, 1)
    th, jh = statevalue(program, spec.theta), statevalue(program, spec.j)
    densh = statevalue(program, spec.dens)
    cellh, totalh = statevalue(program, spec.dens_cell), statevalue(program, spec.total)
    for j in eachindex(theta)
        set!(state, jh, j)
        @test get!(state, cellh) == cell_kernel(theta, y, 0.2, 1.3, j)
    end
    @test get!(state, densh) == dens_kernel(theta, y, 0.2, 1.3, 1)
    @test get!(state, totalh) == sum(dens_kernel(theta, y, 0.2, 1.3, 1))
    @test_throws BoundsError (set!(state, jh, 5); get!(state, cellh))

    # Invalidation and cut points are unchanged: the plate keeps its own slot.
    set!(state, jh, 2)
    mutate!(t -> (t[2] = 0.7), state, th)
    moved = [0.0, 0.7, -0.5, 0.4]
    @test get!(state, cellh) == cell_kernel(moved, y, 0.2, 1.3, 2)
    @test get!(state, totalh) == sum(dens_kernel(moved, y, 0.2, 1.3, 1))
    freeze!(state, densh)
    mutate!(t -> (t[3] = 2.0), state, th)
    @test get!(state, totalh) == sum(dens_kernel(moved, y, 0.2, 1.3, 1))
    unfreeze!(state, densh)
    moved[3] = 2.0
    @test get!(state, totalh) == sum(dens_kernel(moved, y, 0.2, 1.3, 1))

    # With typed ports, a cell read after `set!` of its index allocates nothing.
    @test _reactive_cell_read_allocations(state, jh, cellh) == 0

    scan_program = prepare_reactive(_reactive_native_scan)
    @test any(op -> op isa ReactiveKernels.PreparedKernel,
              first(scan_program.getters).callables)
    xs = [0.5, 1.0, 2.0]
    scan_state = scan_program(xs)
    lasth = statevalue(scan_program, _reactive_native_scan.last_value)
    @test get!(scan_state, lasth) == prepare(_reactive_native_scan)(xs)
    mutate!(v -> (v[1] = 1.5), scan_state, statevalue(scan_program, _reactive_native_scan.xs))
    @test get!(scan_state, lasth) == 4.5
end

# Element-level invalidation (decision `0opsm1w`): `touch!`/`mutate!` at an
# index rerun only the cells of a plate that read the changed elements, and a
# `sum` over the plate reuses those cells. A cell counts its evaluations.
const _CELL_EVALUATIONS = Ref(0)
_counted_cell(t) = (_CELL_EVALUATIONS[] += 1; t)
# Reading the cell's own `yj` keeps the call in the cell loop: a call that
# reads only shared values is hoisted out of it and runs once per plate.
_counted_cell(t, yj) = (_CELL_EVALUATIONS[] += 1; t)

@kernel _reactive_cells_hier(theta::Vector{Float64}, y::Vector{Vector{Float64}},
                             mu::Float64, tau::Float64) = begin
    dens::Vector{Float64} = plate(theta, y) do t, yj
        s::Float64 = _counted_cell(t)
        v::Float64 = -0.5 * ((s - mu) / tau)^2 - log(tau) -
            0.5 * sum(x -> abs2(x - s), yj)
        v
    end
    total::Float64 = sum(dens)
    return total
end

# A plate that reads theta whole (captured, so shared by every cell); its
# cells read `y` at their own position.
@kernel _reactive_cells_shared(theta::Vector{Float64}, y::Vector{Vector{Float64}},
                               mu::Float64, tau::Float64) = begin
    dens::Vector{Float64} = plate(y) do yj
        s::Float64 = _counted_cell(theta[1], yj)
        v::Float64 = -0.5 * ((s - mu) / tau)^2 - 0.5 * sum(x -> abs2(x - s), yj)
        v
    end
    total::Float64 = sum(dens)
    return total
end

function _cells_reference(theta, y, mu, tau)
    dens = [-0.5 * ((theta[j] - mu) / tau)^2 - log(tau) -
            0.5 * sum(x -> abs2(x - theta[j]), y[j]) for j in eachindex(theta)]
    dens, sum(dens)
end

function _cells_move_allocations(state, th, totalh, j, v)
    mutate!(t -> (t[j] = v), state, th, j)
    get!(state, totalh)
    @allocated begin
        mutate!(t -> (t[j] = v + 1), state, th, j)
        get!(state, totalh)
    end
end

@testset "compiled reactive state: element-level invalidation of plate cells" begin
    spec = _reactive_cells_hier
    have = (:theta, :y, :mu, :tau)
    program = prepare_reactive(spec; have, want = (:dens, :total))
    @test length(program.cells) == 1
    whole = prepare(spec; have, want = :dens)
    J = 40
    y = [collect(range(-1.0, 1.0; length = 5)) .+ 0.1j for j in 1:J]
    theta = [0.1j for j in 1:J]
    mu, tau = 0.3, 1.4
    state = program(copy(theta), y, mu, tau)
    th, muh = statevalue(program, spec.theta), statevalue(program, spec.mu)
    densh, totalh = statevalue(program, spec.dens), statevalue(program, spec.total)
    _CELL_EVALUATIONS[] = 0
    @test get!(state, totalh) ≈ last(_cells_reference(theta, y, mu, tau))
    @test _CELL_EVALUATIONS[] == J

    # One changed element reruns its one cell; the total reruns none.
    for (step, j) in enumerate((3, 17, 3, 40, 1))
        v = 0.25 * step - 0.5
        _CELL_EVALUATIONS[] = 0
        mutate!(t -> (t[j] = v), state, th, j)
        theta[j] = v
        @test get!(state, totalh) ≈ last(_cells_reference(theta, y, mu, tau)) rtol = 1e-14
        @test _CELL_EVALUATIONS[] == 1
    end
    # The plate equals a whole recomputation bit for bit.
    @test get!(state, densh) == whole(theta, y, mu, tau)
    # A changed shared value reruns every cell.
    _CELL_EVALUATIONS[] = 0
    mu = 0.7
    set!(state, muh, mu)
    @test get!(state, totalh) ≈ last(_cells_reference(theta, y, mu, tau))
    @test _CELL_EVALUATIONS[] == J
    # Several elements at once, a CartesianIndex, and `touch!` after an
    # in-place write.
    _CELL_EVALUATIONS[] = 0
    mutate!(t -> (t[[2, 5, 9]] .= (1.0, 2.0, 3.0)), state, th, [2, 5, 9])
    theta[[2, 5, 9]] .= (1.0, 2.0, 3.0)
    get!(state, th)[CartesianIndex(11)] = -1.0
    touch!(state, th, CartesianIndex(11))
    theta[11] = -1.0
    @test get!(state, totalh) ≈ last(_cells_reference(theta, y, mu, tau)) rtol = 1e-14
    @test _CELL_EVALUATIONS[] == 4
    # Without an index every cell reruns, as before.
    _CELL_EVALUATIONS[] = 0
    touch!(state, th)
    get!(state, totalh)
    @test _CELL_EVALUATIONS[] == J

    # The index is checked before the mutation runs.
    @test_throws BoundsError mutate!(t -> (t[1] = 99.0), state, th, J + 1)
    @test get!(state, th)[1] == theta[1]
    @test_throws ArgumentError touch!(state, muh, 1)

    # A plate value handed out is not overwritten by a later cell change.
    handed = get!(state, densh)
    before = copy(handed)
    mutate!(t -> (t[4] = 5.0), state, th, 4)
    theta[4] = 5.0
    @test handed == before
    @test get!(state, densh) == whole(theta, y, mu, tau)

    # A value installed by `assign!` recomputes from its recipe on a change.
    ReactiveKernels.assign!(state, totalh, 123.0)
    @test get!(state, totalh) == 123.0
    mutate!(t -> (t[6] = 0.5), state, th, 6)
    theta[6] = 0.5
    @test get!(state, totalh) ≈ last(_cells_reference(theta, y, mu, tau)) rtol = 1e-14
    # A frozen plate stays as frozen.
    freeze!(state, densh)
    frozen_value = copy(get!(state, densh))
    mutate!(t -> (t[7] = 0.5), state, th, 7)
    theta[7] = 0.5
    @test get!(state, densh) == frozen_value
    unfreeze!(state, densh)
    @test get!(state, totalh) ≈ last(_cells_reference(theta, y, mu, tau)) rtol = 1e-14

    # Copies continue independently.
    other = copy(state)
    mutate!(t -> (t[8] = -2.0), other, th, 8)
    @test get!(state, totalh) ≈ last(_cells_reference(theta, y, mu, tau)) rtol = 1e-14
    moved = copy(theta); moved[8] = -2.0
    @test get!(other, totalh) ≈ last(_cells_reference(moved, y, mu, tau)) rtol = 1e-14
    copyto!(state, other)
    theta = moved
    mutate!(t -> (t[9] = 1.5), state, th, 9)
    theta[9] = 1.5
    @test get!(state, totalh) ≈ last(_cells_reference(theta, y, mu, tau)) rtol = 1e-14

    # Many moves preserve the reduction order of a fresh sum.
    fresh = program(copy(theta), y, mu, tau)
    get!(fresh, totalh)
    for step in 1:(3J)
        j = mod1(7step, J)
        v = sin(step)
        _CELL_EVALUATIONS[] = 0
        mutate!(t -> (t[j] = v), fresh, th, j)
        theta[j] = v
        @test _CELL_EVALUATIONS[] == 1
        @test get!(fresh, totalh) == sum(whole(theta, y, mu, tau))
    end
    @test get!(fresh, densh) == whole(theta, y, mu, tau)

    # A move with typed ports allocates nothing.
    @test _cells_move_allocations(fresh, th, totalh, 12, 0.25) == 0

    # A plate reading the array whole reruns every cell when one element
    # changes; its per-cell argument `y` still takes element-level changes.
    shared = prepare_reactive(_reactive_cells_shared; have, want = (:total,))
    sstate = shared(copy(theta), copy(y), mu, tau)
    stheta = statevalue(shared, _reactive_cells_shared.theta)
    sy = statevalue(shared, _reactive_cells_shared.y)
    stotal = statevalue(shared, _reactive_cells_shared.total)
    swhole = prepare(_reactive_cells_shared; have, want = :total)
    get!(sstate, stotal)
    _CELL_EVALUATIONS[] = 0
    mutate!(t -> (t[1] = 0.0), sstate, stheta, 1)
    theta[1] = 0.0
    value = get!(sstate, stotal)
    @test _CELL_EVALUATIONS[] == J
    @test value == swhole(theta, y, mu, tau)
    _CELL_EVALUATIONS[] = 0
    moved_y = copy(y); moved_y[5] = [0.5]
    mutate!(ys -> (ys[5] = [0.5]), sstate, sy, 5)
    value = get!(sstate, stotal)
    @test _CELL_EVALUATIONS[] == 1
    @test value ≈ swhole(theta, moved_y, mu, tau) rtol = 1e-14
end

@kernel _reactive_squares(x::Vector{Float64}) = begin
    items::Vector{Float64} = plate(x) do xi
        term::Float64 = xi * xi
        term
    end
    total::Float64 = sum(items)
    return total
end

@kernel _reactive_adjust(total::Float64) = begin
    answer::Float64 = total + 7.0
end

@testset "indexed replacement recovers the small terms in a composed result" begin
    g = compose(_reactive_squares, _reactive_adjust)
    program = prepare_reactive(g; have = :x, want = (:items, :total, :answer))
    fresh = prepare(g; have = :x, want = :answer)
    for replacement in (0.0, 2.0)
        x = [1e10, 1.0, 1.0]
        state = program(x)
        @test get!(state, g.answer) == fresh(x)
        borrowed = get!(state, g.items)
        mutate!(v -> (v[1] = replacement), state, g.x, 1)
        @test get!(state, g.answer) == fresh(x) == replacement^2 + 9.0
        @test get!(state, g.total) == replacement^2 + 2.0
        @test get!(state, g.items) == abs2.(x)
        @test borrowed == [1e20, 1.0, 1.0]
    end
end

@kernel _reactive_terms(x::Vector{Float64}) = begin
    terms::Vector{Float64} = plate(x) do xi
        term::Float64 = _counted_cell(xi)
        term
    end
    total::Float64 = sum(terms)
    return total
end

@testset "indexed sums follow Julia's reduction order across blocks" begin
    g = _reactive_terms
    program = prepare_reactive(g; have = :x, want = (:terms, :total))
    xh, th = statevalue(program, g.x), statevalue(program, g.total)
    x = [1e20, 1.0, -1e20, 0.0]
    state = program(x)
    get!(state, th)
    mutate!(v -> (v[4] = 1.0), state, xh, 4)
    @test get!(state, th) == sum(x)

    for n in (1024, 1025, 2049, 4096, 8193)
        x = [sin(i) for i in 1:n]
        x[1] = 1e20
        state = program(x)
        @test get!(state, th) == sum(x)
        for (i, value) in ((1, 0.0), (n, -1e20), (1, 1e20), (n, 2.0), (1, 0.0),
                           (cld(n, 2), Inf), (1, -Inf), (1, 3.0), (cld(n, 2), 0.0))
            _CELL_EVALUATIONS[] = 0
            mutate!(v -> (v[i] = value), state, xh, i)
            @test isequal(get!(state, th), sum(x))
            @test _CELL_EVALUATIONS[] == 1
        end
        x[1] = 4.0
        x[n] = -6.0
        touch!(state, xh, (n, 1, n))
        @test get!(state, th) == sum(x)
        @test _cells_move_allocations(state, xh, th, 1, 0.5) == 0
    end

    # A full refresh changes a different block but leaves the total at 1e20.
    x = ones(4096)
    state = program(x)
    get!(state, th)
    mutate!(v -> (v[1] = 1e20), state, xh, 1)
    before = get!(state, th)
    x[end] = 20.0
    touch!(state, xh)
    @test get!(state, th) == before == sum(x)
    mutate!(v -> (v[1] = 0.0), state, xh, 1)
    @test get!(state, th) == sum(x) == 4114.0

    other = copy(state)
    mutate!(v -> (v[end] = 100.0), other, xh, length(x))
    mutate!(v -> (v[1] = 1.0), state, xh, 1)
    @test get!(state, th) == sum(x)
    copyto!(state, other)
    mutate!(v -> (v[1] = 2.0), state, xh, 1)
    @test get!(state, th) == sum(get!(state, xh)) == 4196.0
    @test get!(other, th) == 4194.0

    freeze!(state, th)
    mutate!(v -> (v[end] = 1.0), state, xh, length(x))
    @test get!(state, th) == 4196.0
    unfreeze!(state, th)
    @test get!(state, th) == 4097.0
    mutate!(v -> (v[1] = 1.0), state, xh, 1)
    @test get!(state, th) == 4096.0
end

include("reactive_ownership.jl")
@testset "arrays of a reactive state" begin
    test_reactive_ownership(prepare_reactive)
end
