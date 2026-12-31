using ReactiveKernels, DifferentiationInterface, Enzyme, Test

# A `plate(...) do` cell or `scan(...) do` step reads enclosing names the way a
# Julia closure does: a name it reads without passing it is the whole value,
# never zipped. Closures are the preferred spelling for reading a whole value;
# an explicit `Ref(name)` operand stays supported and lowers to the same program
# (todo `1f3ku0g`, snag `rk-plate-body-ca-091ef037`).

# Program text with every generated local renamed by first appearance, so two
# spellings compare equal exactly when they lower to the same program.
function _closure_program(k)
    names = Dict{String,String}()
    replace(string(code_expr(k)),
            r"var\"[^\"]*\"" => m -> get!(names, m, "v$(length(names) + 1)"))
end

# Follow each call back to the callable table. In a separate
# plate program the caller passes the callable as a positional argument.
# This checks the first call. The counter checks how often it runs.
_called_before_plate_loop(k, f) = _called_before_plate_loop(code_expr(k), k.callables, f)
function _called_before_plate_loop(ast, callables, f)
    expand(_, call, declared) = ReactiveKernels._inline_plate_program(call, declared)
    body = ReactiveKernels._inline_plate_programs(ast; expand)
    order = Symbol[]
    ReactiveKernels._index_run_visit(body) do ex
        if ex.head === :for
            push!(order, :loop)
        elseif ex.head === :call
            slot = ReactiveKernels._callable_slot(ex.args[1])
            slot !== nothing && callables[slot] === f && push!(order, :call)
        end
    end
    :loop in order && first(order) === :call
end

# Each closure kernel below is paired with its `Ref` spelling: the captured
# names passed as trailing `Ref` operands, in the order the body first reads
# them (a generator's iterator before its term), under the same formal names.

@kernel _closure_indexed(x, d) = begin
    cells = plate(eachindex(d), d) do s, dd
        x[s] + dd
    end
    return cells
end
@kernel _closure_indexed_ref(x, d) = begin
    cells = plate(eachindex(d), d, Ref(x)) do s, dd, x
        x[s] + dd
    end
    return cells
end

@kernel _closure_first(x, d) = begin
    cells = plate(d) do dd
        x[1] + dd
    end
    return cells
end

@kernel _closure_length(x, d) = begin
    cells = plate(d) do dd
        length(x) + dd
    end
    return cells
end

# The plate zips `x` and also reads it whole.
@kernel _closure_normalized(x) = begin
    shares = plate(x) do xi
        xi / sum(x)
    end
    return shares
end

@kernel _closure_ragged(xs, d) = begin
    cells = plate(eachindex(d), d) do s, dd
        sum(xs[s]; init = 0.0) * dd + length(xs)
    end
    return cells
end
@kernel _closure_ragged_ref(xs, d) = begin
    cells = plate(eachindex(d), d, Ref(xs)) do s, dd, xs
        sum(xs[s]; init = 0.0) * dd + length(xs)
    end
    return cells
end

# A recipe-computed local read by the cells (defined above them: a statement
# reads only names defined before it, decision 1c6l3c5).
@kernel _closure_derived(x, d) = begin
    shifted = x .+ 1.0
    cells = plate(eachindex(d), d) do s, dd
        shifted[s] * dd
    end
    return cells
end
@kernel _closure_derived_ref(x, d) = begin
    shifted = x .+ 1.0
    cells = plate(eachindex(d), d, Ref(shifted)) do s, dd, shifted
        shifted[s] * dd
    end
    return cells
end

# Captures read inside a generator and inside a lazy arm.
@kernel _closure_generator_branch(x, d) = begin
    cells = plate(d) do dd
        dd > 15 ? sum(x[j] * dd for j in eachindex(x); init = 0.0) : length(x) * dd
    end
    return cells
end
@kernel _closure_generator_branch_ref(x, d) = begin
    cells = plate(d, Ref(x)) do dd, x
        dd > 15 ? sum(x[j] * dd for j in eachindex(x); init = 0.0) : length(x) * dd
    end
    return cells
end

# Nested plates: the inner cell captures an outer-cell local and a kernel port;
# the outer cell captures the port because its inner plate reads it.
@kernel _closure_nested(groups, w) = begin
    totals = plate(groups) do observations
        scaled = observations .* 2.0
        inner = plate(eachindex(observations)) do i
            scaled[i] + w[i]
        end
        sum(inner)
    end
    return totals
end
@kernel _closure_nested_ref(groups, w) = begin
    totals = plate(groups, Ref(w)) do observations, w
        scaled = observations .* 2.0
        inner = plate(eachindex(observations), Ref(scaled), Ref(w)) do i, scaled, w
            scaled[i] + w[i]
        end
        sum(inner)
    end
    return totals
end

@kernel _closure_scan(q::Vector{Float64}, series::Vector{Float64}) = begin
    decay::Float64 = q[1]
    trajectory = scan(series; init = 0.0) do carry, x
        next = decay * carry + q[2] * x
        (next, next)
    end
    total::Float64 = sum(trajectory)
end
@kernel _closure_scan_ref(q::Vector{Float64}, series::Vector{Float64}) = begin
    decay::Float64 = q[1]
    trajectory = scan(series, Ref(decay), Ref(q); init = 0.0) do carry, x, decay, q
        next = decay * carry + q[2] * x
        (next, next)
    end
    total::Float64 = sum(trajectory)
end

# A scan in a plate cell captures the cell's local and a kernel port.
@kernel _closure_scan_in_plate(groups, w::Vector{Float64}) = begin
    totals = plate(groups) do g
        rate = w[1] * length(g)
        trajectory = scan(g; init = 0.0) do carry, x
            next = carry * w[2] + x * rate
            (next, next)
        end
        sum(trajectory; init = 0.0)
    end
    total::Float64 = sum(totals)
end
@kernel _closure_scan_in_plate_ref(groups, w::Vector{Float64}) = begin
    totals = plate(groups, Ref(w)) do g, w
        rate = w[1] * length(g)
        trajectory = scan(g, Ref(w), Ref(rate); init = 0.0) do carry, x, w, rate
            next = carry * w[2] + x * rate
            (next, next)
        end
        sum(trajectory; init = 0.0)
    end
    total::Float64 = sum(totals)
end

# A plate in a scan step captures the step's element and a kernel port.
@kernel _closure_plate_in_scan(xs, w) = begin
    out = scan(xs; init = 0.0) do carry, x
        cells = plate(eachindex(w)) do j
            w[j] * x
        end
        next = carry + sum(cells)
        (next, next)
    end
    return out
end
@kernel _closure_plate_in_scan_ref(xs, w) = begin
    out = scan(xs, Ref(w); init = 0.0) do carry, x, w
        cells = plate(eachindex(w), Ref(w), Ref(x)) do j, w, x
            w[j] * x
        end
        next = carry + sum(cells)
        (next, next)
    end
    return out
end

# A scan in a scan step captures the outer step's element and a kernel port.
@kernel _closure_scan_in_scan(groups, w::Float64) = begin
    out = scan(groups; init = 0.0) do carry, g
        inner = scan(g; init = 0.0) do c, x
            next = c + x * w + length(g)
            (next, next)
        end
        total = carry + sum(inner; init = 0.0)
        (total, total)
    end
    return out
end
@kernel _closure_scan_in_scan_ref(groups, w::Float64) = begin
    out = scan(groups, Ref(w); init = 0.0) do carry, g, w
        inner = scan(g, Ref(w), Ref(g); init = 0.0) do c, x, w, g
            next = c + x * w + length(g)
            (next, next)
        end
        total = carry + sum(inner; init = 0.0)
        (total, total)
    end
    return out
end

# A scan feeding one reducing plate streams the plate's cells inside the carry
# loop; the captured scale is a shared operand there, as `Ref(scale)` is.
@kernel _closure_scan_plate_sum(xs::Vector{Float64}, scale) = begin
    cumulative = scan(xs; init = 0.0) do carry, x
        next = carry + x
        (next, next)
    end
    pointwise = plate(cumulative) do value
        -0.5 * (value / scale)^2
    end
    total::Float64 = sum(pointwise)
    return total
end
@kernel _closure_scan_plate_sum_ref(xs::Vector{Float64}, scale) = begin
    cumulative = scan(xs; init = 0.0) do carry, x
        next = carry + x
        (next, next)
    end
    pointwise = plate(cumulative, Ref(scale)) do value, scale
        -0.5 * (value / scale)^2
    end
    total::Float64 = sum(pointwise)
    return total
end

# A fold written as its own statement of a plain scan step runs in the scan's
# strip region; the captured coefficients and decay are shared operands there.
@kernel _closure_scan_strip(steps, pa, decay) = begin
    out = scan(steps; init = 0.0) do carry, k
        x = 1 / (k + 0.5)
        s = evalpoly(x, pa)
        next = muladd(decay, carry, s)
        (next, next)
    end
    return out
end
@kernel _closure_scan_strip_ref(steps, pa, decay) = begin
    out = scan(steps, Ref(pa), Ref(decay); init = 0.0) do carry, k, pa, decay
        x = 1 / (k + 0.5)
        s = evalpoly(x, pa)
        next = muladd(decay, carry, s)
        (next, next)
    end
    return out
end

# The dose-superposition `get` cell (dose-outer native lowering) and an
# `evalpoly` cell over shared coefficients (coefficient-outer lowering).
@kernel _closure_superposition(observations, shifts, units, weights) = begin
    response = plate(observations) do t
        sum(weights[j] * get(units, t - shifts[j], 0.0) for j in eachindex(shifts);
            init = 0.0)
    end
    return response
end
@kernel _closure_superposition_ref(observations, shifts, units, weights) = begin
    response = plate(observations, Ref(shifts), Ref(weights), Ref(units)) do t, shifts, weights, units
        sum(weights[j] * get(units, t - shifts[j], 0.0) for j in eachindex(shifts);
            init = 0.0)
    end
    return response
end
@kernel _closure_evalpoly(xs, c) = begin
    values = plate(xs) do x
        evalpoly(x, c)
    end
    return values
end
@kernel _closure_evalpoly_ref(xs, c) = begin
    values = plate(xs, Ref(c)) do x, c
        evalpoly(x, c)
    end
    return values
end

# A reader plate over a bound subject domain: a data-only index chain beside a
# live parameter vector read by subject (`reactivekernels-use` §4a).
@kernel _closure_reader(live, kinds_by_subject, read_idx, subjects) = begin
    out = plate(subjects) do s
        kinds = kinds_by_subject[s]
        read_positions = findall(isone, kinds)
        observation_operations = read_positions[read_idx[s]]
        sum(live[observation_operations]; init = 0.0) * live[s]
    end
    total::Float64 = sum(out)
end
@kernel _closure_reader_ref(live, kinds_by_subject, read_idx, subjects) = begin
    out = plate(subjects, Ref(kinds_by_subject), Ref(read_idx), Ref(live)) do s, kinds_by_subject, read_idx, live
        kinds = kinds_by_subject[s]
        read_positions = findall(isone, kinds)
        observation_operations = read_positions[read_idx[s]]
        sum(live[observation_operations]; init = 0.0) * live[s]
    end
    total::Float64 = sum(out)
end

@testset "plate and scan closures read whole enclosing values" begin
    x, d = [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]
    @test prepare(_closure_first)(x, d) == [11.0, 21.0, 31.0]
    @test prepare(_closure_length)(x, d) == [13.0, 23.0, 33.0]
    @test prepare(_closure_indexed)(x, d) == [11.0, 22.0, 33.0]
    # A capture of another length than the plate axis is not broadcast.
    @test prepare(_closure_first)([1.0, 2.0], d) == [11.0, 21.0, 31.0]
    @test prepare(_closure_normalized)(x) == x ./ sum(x)

    xs = [[1.0, 2.0], Float64[], [3.0]]
    @test prepare(_closure_ragged)(xs, d) ==
          [sum(xs[s]; init = 0.0) * d[s] + 3 for s in eachindex(d)]
    @test prepare(_closure_derived)(x, d) == (x .+ 1.0) .* d
    @test prepare(_closure_generator_branch)(x, d) ==
          [dd > 15 ? sum(x) * dd : 3dd for dd in d]

    groups, w = [[1.0, 2.0], [4.0]], [0.5, 0.25]
    @test prepare(_closure_nested)(groups, w) ==
          [sum(2.0 .* g .+ w[eachindex(g)]) for g in groups]

    q, series = [0.6, 1.5], [0.5, -1.0, 2.0, 0.25]
    @test prepare(_closure_scan)(q, series) ≈
          sum(accumulate((c, s) -> q[1] * c + q[2] * s, series; init = 0.0))
    sgroups = [[1.0, 2.0, 3.0], Float64[], [0.5]]
    expected_scan = sum(sgroups) do g
        sum(accumulate((c, s) -> c * w[2] + s * w[1] * length(g), g; init = 0.0);
            init = 0.0)
    end
    @test prepare(_closure_scan_in_plate)(sgroups, w) ≈ expected_scan
    @test prepare(_closure_plate_in_scan)([1.0, 2.0], w) ≈ cumsum([1.0, 2.0] .* sum(w))
    @test prepare(_closure_scan_in_scan)(sgroups, 0.5) ≈ cumsum(map(sgroups) do g
        sum(accumulate((c, x) -> c + 0.5x + length(g), g; init = 0.0); init = 0.0)
    end)
    @test prepare(_closure_scan_plate_sum)(series, 1.5) ≈
          sum(v -> -0.5 * (v / 1.5)^2, cumsum(series))
    # The streamed plate stores no scan vector, closure or not.
    @test !occursin("similar", _closure_program(prepare(_closure_scan_plate_sum)))

    # Live and bound captures give the same values.
    @test prepare(_closure_indexed; bound = (; x))(d) == [11.0, 22.0, 33.0]
    @test prepare(_closure_ragged; bound = (; xs))(d) == prepare(_closure_ragged)(xs, d)
end

@testset "closures lower exactly as their Ref spelling" begin
    x, d = [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]
    xs = [[1.0, 2.0], Float64[], [3.0]]
    groups, w = [[1.0, 2.0], [4.0]], [0.5, 0.25]
    q, series = [0.6, 1.5], [0.5, -1.0, 2.0, 0.25]
    sgroups = [[1.0, 2.0, 3.0], Float64[], [0.5]]
    shifts, units, weights = [0, 2, 5], collect(1.0:8.0), [0.5, 1.0, 0.25]
    coefficients = [1.0, -0.5, 0.25, 0.125]
    cases = (
        (_closure_indexed, _closure_indexed_ref, (x, d)),
        (_closure_ragged, _closure_ragged_ref, (xs, d)),
        (_closure_derived, _closure_derived_ref, (x, d)),
        (_closure_generator_branch, _closure_generator_branch_ref, (x, d)),
        (_closure_nested, _closure_nested_ref, (groups, w)),
        (_closure_scan, _closure_scan_ref, (q, series)),
        (_closure_scan_in_plate, _closure_scan_in_plate_ref, (sgroups, w)),
        (_closure_plate_in_scan, _closure_plate_in_scan_ref, ([1.0, 2.0], w)),
        (_closure_scan_in_scan, _closure_scan_in_scan_ref, (sgroups, 0.5)),
        (_closure_scan_plate_sum, _closure_scan_plate_sum_ref, (series, 1.5)),
        (_closure_scan_strip, _closure_scan_strip_ref,
         (0:299, coefficients, 0.75)),
        (_closure_superposition, _closure_superposition_ref,
         (1:8, shifts, units, weights)),
        (_closure_evalpoly, _closure_evalpoly_ref,
         (collect(range(-1.0, 1.0; length = 70)), coefficients)),
    )
    # Equal programs include the native loop-order lowerings: the superposition
    # cell's dose-outer loop and the evalpoly cell's coefficient-outer chunks.
    for (closure, reffed, args) in cases
        k, r = prepare(closure), prepare(reffed)
        @test _closure_program(k) == _closure_program(r)
        @test k(args...) == r(args...)
    end
end

@testset "bound= caching treats a capture like a Ref operand" begin
    caches(p) = sort([only(r.outputs).name for r in p.recipes
                      if r.op isa ReactiveKernels._BoundConstant &&
                         startswith(String(only(r.outputs).name), "bound_plate_")])
    kinds = [[1, 2, 1, 1, 3], [2, 1, 1, 3, 1, 1], [3, 3]]
    read_idx = [[1, 3], [2, 4], Int[]]
    data = (; kinds_by_subject = kinds, read_idx, subjects = 1:3)
    k = prepare(_closure_reader; bound = data)
    r = prepare(_closure_reader_ref; bound = data)
    @test !isempty(caches(k.plan))
    @test caches(k.plan) == caches(r.plan)
    @test _closure_program(k) == _closure_program(r)
    for live in (collect(1.0:6.0), [0.5, -1.0, 2.0, 3.0, 0.0, 7.0])
        @test k(live) == r(live) == prepare(_closure_reader)(live, kinds, read_idx, 1:3)
    end

    # A bound capture lowers as the bound `Ref` operand.
    x, d = [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]
    @test _closure_program(prepare(_closure_indexed; bound = (; x))) ==
          _closure_program(prepare(_closure_indexed_ref; bound = (; x)))
end

@testset "native Reverse differentiates a capture as its Ref spelling" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    function value_gradient(spec, active, args...; bound = (;))
        kernel = isempty(bound) ? prepare(spec) : prepare(spec; bound)
        prepared = prepare_ad(kernel, backend, args...; active)
        ad_value_and_gradient(prepared, args...)
    end

    q, series = [0.6, 1.5], [0.5, -1.0, 2.0, 0.25]
    @test value_gradient(_closure_scan, :q, q, series) ==
          value_gradient(_closure_scan_ref, :q, q, series)

    w, sgroups = [0.5, 0.25], [[1.0, 2.0, 3.0], Float64[], [0.5]]
    closure = value_gradient(_closure_scan_in_plate, :w, sgroups, w)
    @test closure == value_gradient(_closure_scan_in_plate_ref, :w, sgroups, w)
    reference(w) = sum(sgroups) do g
        sum(accumulate((c, s) -> c * w[2] + s * w[1] * length(g), g; init = 0.0);
            init = 0.0)
    end
    fd = map(eachindex(w)) do i
        e = zeros(length(w)); e[i] = 1e-6
        (reference(w .+ e) - reference(w .- e)) / 2e-6
    end
    @test last(closure) ≈ fd rtol = 1e-6

    kinds = [[1, 2, 1, 1, 3], [2, 1, 1, 3, 1, 1], [3, 3]]
    read_idx = [[1, 3], [2, 4], Int[]]
    bound = (; kinds_by_subject = kinds, read_idx, subjects = 1:3)
    live = [0.5, -1.0, 2.0, 3.0, 0.0, 7.0]
    @test value_gradient(_closure_reader, :live, live; bound) ==
          value_gradient(_closure_reader_ref, :live, live; bound)
end

@testset "Ref operands of plate and scan do-blocks remain supported" begin
    # A `Ref` operand is valid even when Julia treats deprecations as errors.
    script = """
    using ReactiveKernels
    @kernel _ref_plate(xs, scale) = begin
        out = plate(xs, Ref(scale)) do x, s
            x * s
        end
        return out
    end
    @kernel _ref_scan(xs, w) = begin
        out = scan(xs, Ref(w); init = 0.0) do c, x, ww
            (c + x * ww, c)
        end
        return out
    end
    @kernel _ref_closure(xs, scale) = begin
        out = plate(xs) do x
            x * scale
        end
        return out
    end
    println(prepare(_ref_plate)([1.0, 2.0], 3.0) ==
            prepare(_ref_closure)([1.0, 2.0], 3.0) &&
            prepare(_ref_scan)([1.0, 2.0], 3.0) == [0.0, 3.0])
    """
    out = read(`$(Base.julia_cmd()) --startup-file=no --depwarn=error
                 --project=$(Base.active_project()) -e $script`, String)
    @test strip(out) == "true"
end

# A subexpression of a cell that reads only shared values runs once per call,
# above the cell loop, as if the author had named it (snag
# `plate-body-evalu-4235a1ca`). The counter only shows where a value is
# computed; nothing else in these cells has an effect.
const _SHARED_CALLS = Ref(0)
_counted_exp(x) = (_SHARED_CALLS[] += 1; exp(x))
_shared_decay(t, dose, k) = dose .* exp.(-k .* t)

@kernel _shared_inline(t, dose, log_k) = begin
    cells = plate(t, dose) do t, dose
        _shared_decay(t, dose, _counted_exp(log_k))
    end
    return cells
end
@kernel _shared_named(t, dose, log_k) = begin
    cells = plate(t, dose) do t, dose
        k = _counted_exp(log_k)
        _shared_decay(t, dose, k)
    end
    return cells
end
@kernel _shared_loop(t, dose, log_k) = begin
    @plate for i in eachindex(t, dose)
        loc[i] = _shared_decay(t[i], dose[i], _counted_exp(log_k))
    end
    return loc
end
@kernel _shared_density(y, mu, log_sigma) = begin
    cells = plate(y) do yi
        -0.5 * ((yi - mu) / exp(log_sigma))^2 - log_sigma
    end
    total = sum(cells)
    return total
end
# A generator reading the cell, a mutating call's arguments and an index
# reading `end` keep their own evaluation. A lazy arm's shared value runs at the
# first cell that takes the arm (`test_plate_shared_branch.jl`).
@kernel _shared_lazy(x, k) = begin
    cells = plate(x) do xi
        xi > 0 ? xi * _counted_exp(k) : -xi
    end
    return cells
end
@kernel _shared_generator(x, w, k) = begin
    cells = plate(x) do xi
        sum(wj * xi * _counted_exp(k) for wj in w; init = 0.0) +
            sum(wj * _counted_exp(k) for wj in w; init = 0.0)
    end
    return cells
end
@kernel _shared_mutating(x, k) = begin
    cells = plate(x) do xi
        sum(push!(Float64[k], xi))
    end
    return cells
end
@kernel _shared_field_evalpoly(xs, p) = begin
    ys = plate(xs) do x
        evalpoly(x, p.coefficients)
    end
    return ys
end
@kernel _shared_index_bound(x, m, n) = begin
    cells = plate(x) do xi
        m[xi, end - n]
    end
    return cells
end

@testset "shared subexpressions of a plate cell run once per call" begin
    t = [[0.5, 1.5], Float64[], [0.7, 1.1, 2.0]]
    dose = [1.0, 2.0, 1.5]
    expected = [_shared_decay(ti, d, exp(0.3)) for (ti, d) in zip(t, dose)]
    for spec in (_shared_inline, _shared_named, _shared_loop)
        k = prepare(spec)
        _SHARED_CALLS[] = 0
        @test k(t, dose, 0.3) == expected
        @test _SHARED_CALLS[] == 1
        @test _called_before_plate_loop(k, _counted_exp)
    end
    # The lifted value is one more invariant recipe of the cell.
    cell(spec) = only(r for r in plan(spec).recipes if recipe_kind(r) === :plate)
    @test length(plate_body(cell(_shared_inline)).recipes) ==
          length(plate_body(cell(_shared_named)).recipes) == 2

    x = [1.0, -2.0, 3.0]
    _SHARED_CALLS[] = 0
    @test prepare(_shared_lazy)(x, 0.5) == [1.0, 2.0, 3.0] .* [exp(0.5), 1.0, exp(0.5)]
    @test _SHARED_CALLS[] == 1
    w = [0.25, 0.5]
    _SHARED_CALLS[] = 0
    @test prepare(_shared_generator)(x, w, 0.5) ≈
          [sum(w) * xi * exp(0.5) + sum(w) * exp(0.5) for xi in x]
    @test _SHARED_CALLS[] == length(x) * length(w) + length(w)
    @test prepare(_shared_mutating)(x, 0.5) == x .+ 0.5
    # A field read of a shared value is lifted as well, so an `evalpoly` cell
    # over it runs coefficient-outer like `c = p.coefficients; evalpoly(x, c)`.
    p = (; coefficients = [1.0, -0.25, 0.125, 0.3])
    field = prepare(_shared_field_evalpoly)
    @test occursin("_plate_evalpoly_ready", string(ReactiveKernels.code_expr(field)))
    @test field(x, p) == evalpoly.(x, Ref(p.coefficients))
    m = reshape(collect(1.0:12.0), 3, 4)
    @test prepare(_shared_index_bound)([1, 3], m, 1) == [m[1, 3], m[3, 3]]

    # Native Reverse through the lifted value.
    y, mu, log_sigma = [0.5, -1.0, 2.0, 0.25], 0.2, 0.3
    prepared = prepare_ad(prepare(_shared_density), AutoEnzyme(; mode = Enzyme.Reverse),
                          y, mu, log_sigma; active = :log_sigma)
    value, gradient = ad_value_and_gradient(prepared, y, mu, log_sigma)
    z = (y .- mu) ./ exp(log_sigma)
    @test value ≈ sum(-0.5 .* z .^ 2 .- log_sigma)
    @test gradient ≈ sum(z .^ 2 .- 1)
end

# A zipped plate argument declared as a number is the same in every cell, so
# its cell subexpressions run once per call, as for a `Ref` operand.
@kernel _scalar_arg_inline(t, dose, log_k::Float64) = begin
    cells = plate(t, dose, log_k) do t, dose, lk
        _shared_decay(t, dose, _counted_exp(lk))
    end
    return cells
end
@kernel _scalar_arg_local(t, dose, a) = begin
    log_k::Float64 = 2a
    cells = plate(t, dose, log_k) do t, dose, lk
        _shared_decay(t, dose, _counted_exp(lk))
    end
    return cells
end
@kernel _scalar_arg_lazy(x, k::Float64) = begin
    cells = plate(x, k) do xi, ki
        xi > 0 ? xi * _counted_exp(ki) : -xi
    end
    return cells
end
@kernel _scalar_arg_density(y, mu::Float64, log_sigma::Float64) = begin
    cells = plate(y, mu, log_sigma) do yi, m, ls
        -0.5 * ((yi - m) / exp(ls))^2 - ls
    end
    total = sum(cells)
    return total
end

@testset "subexpressions of a number-typed plate argument run once per call" begin
    t = [[0.5, 1.5], Float64[], [0.7, 1.1, 2.0]]
    dose = [1.0, 2.0, 1.5]
    for (spec, arg, log_k) in ((_scalar_arg_inline, 0.3, 0.3),
                               (_scalar_arg_local, 0.15, 2 * 0.15))
        k = prepare(spec)
        _SHARED_CALLS[] = 0
        @test k(t, dose, arg) == [_shared_decay(ti, d, exp(log_k)) for (ti, d) in zip(t, dose)]
        @test _SHARED_CALLS[] == 1
        @test _called_before_plate_loop(k, _counted_exp)
    end
    cell(spec) = only(r for r in plan(spec).recipes if recipe_kind(r) === :plate)
    @test length(plate_body(cell(_scalar_arg_inline)).recipes) == 2

    x = [1.0, -2.0, 3.0]
    _SHARED_CALLS[] = 0
    @test prepare(_scalar_arg_lazy)(x, 0.5) == [1.0, 2.0, 3.0] .* [exp(0.5), 1.0, exp(0.5)]
    @test _SHARED_CALLS[] == 1

    # Native Reverse through the lifted value of an active zipped argument.
    y, mu, log_sigma = [0.5, -1.0, 2.0, 0.25], 0.2, 0.3
    prepared = prepare_ad(prepare(_scalar_arg_density), AutoEnzyme(; mode = Enzyme.Reverse),
                          y, mu, log_sigma; active = :log_sigma)
    value, gradient = ad_value_and_gradient(prepared, y, mu, log_sigma)
    z = (y .- mu) ./ exp(log_sigma)
    @test value ≈ sum(-0.5 .* z .^ 2 .- log_sigma)
    @test gradient ≈ sum(z .^ 2 .- 1)
end

# A cell local named like a kernel value: the step closure and the `map`
# closure read the cell's local, as Julia closures do, not the kernel value of
# that name that the plate itself computes (a self-dependency otherwise).
@kernel _closure_shadowing_local(groups, w::Vector{Float64}) = begin
    cells = plate(groups) do g
        rate = w[1] * length(g)
        trajectory = scan(g; init = 0.0) do carry, x
            next = carry * w[2] + x * rate
            (next, next)
        end
        scaled = map(x -> x * rate, g)
        (rate, sum(trajectory; init = 0.0) + sum(scaled; init = 0.0))
    end
    rate = plate(cells) do c
        c[1]
    end
    totals = plate(cells) do c
        c[2]
    end
    total::Float64 = sum(totals) + sum(rate)
end

@testset "a closure reads its cell's local, not a kernel value of that name" begin
    groups, w = [[1.0, 2.0, 3.0], Float64[], [0.5]], [0.5, 0.25]
    expected = sum(groups) do g
        rate = w[1] * length(g)
        trajectory = accumulate((c, x) -> c * w[2] + x * rate, g; init = 0.0)
        rate + sum(trajectory; init = 0.0) + sum(g .* rate; init = 0.0)
    end
    @test prepare(_closure_shadowing_local)(groups, w) ≈ expected
end
