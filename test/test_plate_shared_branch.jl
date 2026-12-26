module PlateSharedBranchTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal, student_t,
    beta_prime, f_dist

# A plate cell whose lazy branch reads only shared values takes the same arm
# at every cell. The native lowering decides it once per call and runs the
# taken arm's cells alone, so the arm's own shared work is a cell invariant
# (snag `rkppl-normal-lik-31ec97aa`). The counter only shows where a value is
# computed; nothing else in these cells has an effect.
const _ARM_CALLS = Ref(0)
_counted_log(s) = (_ARM_CALLS[] += 1; log(s))

@kernel _counted_child(x, s) = begin
    normalizer = _counted_log(s)
    return x * normalizer
end
@kernel _guarded_child(x::Vector{Float64}, s::Float64, take::Bool) = begin
    cells = plate(x, s, take) do xi, si, selected
        if selected
            density = _counted_child(xi, si)
            density + xi
        else
            -xi
        end
    end
    total::Float64 = sum(cells)
    return total
end

@testset "graph children retain shared work inside lazy arms" begin
    for n in (0, 3, 11), bind_condition in (false, true), take in (false, true)
        x = collect(1.0:n)
        prepared = prepare(_guarded_child;
            bound = bind_condition ? (; x, take) : (; x))
        s = take ? 2.0 : -1.0
        _ARM_CALLS[] = 0
        result = bind_condition ? prepared(s) : prepared(s, take)
        @test result ≈ (take ? sum(x) * (log(s) + 1) : -sum(x))
        @test _ARM_CALLS[] == (take && n > 0 ? 1 : 0)
    end
end

# The support guard of a Normal observation with a shared scale.
@kernel _guarded_normal(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    pointwise = plate(y, mu, sigma) do y, mu, sigma
        if sigma > 0
            (normal(mu, sigma)).logpdf(y)
        else
            -Inf
        end
    end
    total::Float64 = sum(pointwise)
    return total
end
@kernel _guarded_pointwise(y::Vector{Float64}, mu::Vector{Float64}, sigma::Float64) = begin
    pointwise = plate(y, mu, sigma) do y, mu, sigma
        sigma > 0 ? (normal(mu, sigma)).logpdf(y) : -Inf
    end
    return pointwise
end
# A captured scale is shared; the arm's inline call is an invariant of that arm.
@kernel _guarded_captured(x, s) = begin
    cells = plate(x) do xi
        s > 0 ? xi * _counted_log(s) : -Inf
    end
    total = sum(cells)
    return total
end
@kernel _guarded_untyped(x, s) = begin
    cells = plate(x, s) do xi, si
        si > 0 ? xi * log(si) : -xi
    end
    total = sum(cells)
end
@kernel _guarded_elseif(x, s) = begin
    cells = plate(x) do xi
        if s > 1
            xi * _counted_log(s)
        elseif s > 0
            xi + _counted_log(s)
        else
            -Inf
        end
    end
    total = sum(cells)
    return total
end
# A condition that throws on an invalid shared value is not evaluated over an
# empty domain, exactly as the per-cell branch.
@kernel _guarded_throwing(x, s) = begin
    cells = plate(x) do xi
        sqrt(s) > 1 ? xi * _counted_log(s) : 0.0
    end
    total = sum(cells)
    return total
end
# A condition that reads the cell keeps its branch in every cell; the arm's
# shared work runs at the first cell that takes the arm.
@kernel _lane_guard(x, s) = begin
    cells = plate(x) do xi
        xi > 0 ? xi * _counted_log(s) : -xi
    end
    return cells
end
@kernel _lane_guard_total(x, s) = begin
    cells = plate(x) do xi
        xi > 0 ? xi * _counted_log(s) : -xi
    end
    total = sum(cells)
    return total
end
# The throwing shared value runs only once a cell takes its arm.
@kernel _lane_throwing(x, s) = begin
    cells = plate(x) do xi
        xi > 0 ? xi * sqrt(s) : -xi
    end
    total = sum(cells)
    return total
end

# The branch belongs to a constructed endpoint rather than the plate cell's
# own source. Its positive arm contains a shared subexpression inside a mixed
# lane/shared recipe; the first positive lane computes it for all later lanes.
@kernel _endpoint_law(scale::Float64) = begin
    logpdf(x::Float64)::Float64 =
        x > 0 ? (twice = 2x; 0.5twice * _counted_log(scale)) : -x
end
@kernel _endpoint_law_plate(x::Vector{Float64}, scale::Float64) = begin
    cells = plate(x) do xi
        _endpoint_law(scale).logpdf(xi)
    end
    total::Float64 = sum(cells)
end
@kernel _endpoint_law_inferred(x::Vector{Float64}, offset::Float64) = begin
    scale = 1 - offset
    cells = plate(x, scale) do xi, si
        _endpoint_law(si).logpdf(xi)
    end
    total::Float64 = sum(cells)
end
# An unannotated scalar read from a preceding plate is shared too. The
# abstract declaration alone cannot prove getindex's result; the native
# plate's body and allocation prove the concrete array it actually produces.
@kernel _guarded_plate_alias(x::Vector{Float64}, u::Vector{Float64}) = begin
    scales::AbstractVector{Float64} = plate(u) do ui
        exp(ui)
    end
    scale = scales[1]
    cells = plate(x, scale) do xi, si
        si > 0 ? xi * _counted_log(si) : -xi
    end
    total::Float64 = sum(cells)
end
@kernel _plate_alias_math(x::Vector{Float64}, u::Vector{Float64}) = begin
    scales::AbstractVector{Float64} = plate(u) do ui
        exp(ui)
    end
    scale = scales[1]
    cells = plate(x, scale) do xi, si
        si > 0 ? xi * log(si) : -xi
    end
    total::Float64 = sum(cells)
end

@kernel _guarded_abstract_plate_alias(x::AbstractVector{Float64}, u::AbstractVector{Float64}) = begin
    scales::AbstractVector{Float64} = plate(u) do ui
        exp(ui)
    end
    scale = scales[1]
    cells = plate(x, scale) do xi, si
        si > 0 ? xi * _counted_log(si) : -xi
    end
    total::Float64 = sum(cells)
end

_after_conversion(::Int) = 2.0
_after_conversion(::Float64) = [2.0, 3.0, 4.0]
@kernel _plate_alias_conversion(x::Vector{Float64}, u::Vector{Int}) = begin
    values::AbstractVector{Float64} = plate(u) do ui
        ui
    end
    scales = _after_conversion(values[1])
    cells = plate(x, scales) do xi, si
        si > 0 ? xi * log(si) : -xi
    end
    total::Float64 = sum(cells)
end
@kernel _endpoint_law_math(scale::Float64) = begin
    logpdf(x::Float64)::Float64 = x > 0 ? x * log(scale) : -x
end
@kernel _endpoint_law_math_plate(x::Vector{Float64}, scale::Float64) = begin
    cells = plate(x) do xi
        _endpoint_law_math(scale).logpdf(xi)
    end
    total::Float64 = sum(cells)
end

@kernel _endpoint_nested(scale::Float64) = begin
    logpdf(x::Float64)::Float64 =
        scale > 0 ? (x > 0 ? log(scale) + x * scale : -x) : -Inf
end
@kernel _endpoint_pair_plate(x::Vector{Float64}, scale::Float64) = begin
    cells = plate(x) do xi
        _endpoint_law_math(scale).logpdf(xi) + _endpoint_nested(scale).logpdf(xi)
    end
    total::Float64 = sum(cells)
end

_collect_between_emissions(ast) = (GC.gc(); ast)

@testset "constructed endpoint operations survive collection between lowerings" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [-2.0, 1.0, 0.5, 4.0]
    for spec in (_endpoint_law_math_plate, _endpoint_pair_plate)
        k = prepare(spec; bound = (; x), passes = (_collect_between_emissions,))
        reference = spec === _endpoint_law_math_plate ?
            s -> 2.0 + 5.5log(s) : s -> 4.0 + 8.5log(s) + 5.5s
        derivative = spec === _endpoint_law_math_plate ?
            s -> 5.5 / s : s -> 8.5 / s + 5.5
        for scale in (0.5, 2.0)
            @test k(scale) ≈ reference(scale)
            ad = prepare_ad(k, backend, scale; active = :scale)
            value, gradient = ad_value_and_gradient(ad, scale)
            @test value ≈ reference(scale)
            @test gradient ≈ derivative(scale)
        end
    end
end

_reference_normal(y, mu, sigma) =
    sigma > 0 ? sum(@. -0.5 * log(2π) - 0.5 * ((y - mu) / sigma)^2 - log(sigma)) : -Inf

function _program(k)
    names = Dict{String,String}()
    replace(string(code_expr(k)),
            r"var\"[^\"]*\"" => m -> get!(names, m, "v$(length(names) + 1)"))
end

@testset "cached preparation honors the plate reverse mode in either order" begin
    y = [0.5, -1.0, 2.0]
    mu = [0.1, 0.2, -0.3]
    for binding in ((;), (; y))
        args = isempty(binding) ? (y, mu, 1.3) : (mu, 1.3)
        prepared(cache, enabled) = with_plate_reverse(enabled) do
            prepare!(cache, _guarded_normal; have = (:y, :mu, :sigma),
                     want = :total, bound = binding)
        end
        factored(k) = occursin("_plate_factor_usable", _program(k))
        expected = Dict(on => factored(prepared(PreparationCache(), on)) for on in (false, true))
        if isempty(binding)
            # Positional calls keep a graph-owned cache for their default boundary.
            for on in (true, false, true)
                with_plate_reverse(on) do
                    @test _guarded_normal(args...) ≈ _reference_normal(y, mu, 1.3)
                    @test factored(ReactiveKernels._kernel_direct_callable(_guarded_normal)) == expected[on]
                end
            end
        end
        for order in ((false, true), (true, false))
            cache = PreparationCache()
            for on in order
                k = prepared(cache, on)
                @test factored(k) == expected[on]
                @test k(args...) ≈ _reference_normal(y, mu, 1.3)
            end
        end
    end
end

@testset "exemplar scalar evidence keeps embedded operation tables aligned" begin
    x = [1.0, 2.0, 3.0]
    k = prepare(_guarded_untyped; exemplars = (x, 2.0))
    @test k(x, 2.0) ≈ sum(x) * log(2.0)
    @test k(x, -2.0) == -sum(x)
end

@testset "scalar aliases of preceding plates keep shared branch work" begin
    k = prepare(_guarded_plate_alias)
    for n in (0, 3, 101), u in ([log(2.0)], [-Inf], [NaN])
        x = collect(1.0:n)
        scale = exp(only(u))
        _ARM_CALLS[] = 0
        @test k(x, u) ≈ (scale > 0 ? sum(x) * log(scale) : -sum(x))
        @test _ARM_CALLS[] == (n > 0 && scale > 0 ? 1 : 0)
    end
    # The sampler's coordinate port is abstractly declared; its exact HAVE
    # type comes from exemplar preparation. That evidence must reach aliases
    # too, while the emitted arm and its callable table remain aligned.
    typed = prepare(_guarded_abstract_plate_alias; exemplars=([1.0], [0.0]))
    for n in (0, 3, 101), u in ([log(2.0)], [-Inf], [NaN])
        x = collect(1.0:n)
        scale = exp(only(u))
        _ARM_CALLS[] = 0
        @test typed(x, u) ≈ (scale > 0 ? sum(x) * log(scale) : -sum(x))
        @test _ARM_CALLS[] == (n > 0 && scale > 0 ? 1 : 0)
    end
    sizes = Int[]
    for n in (0, 3, 101)
        x = collect(1.0:n)
        bound = prepare(_guarded_plate_alias; bound = (; x))
        _ARM_CALLS[] = 0
        @test bound([log(2.0)]) ≈ sum(x) * log(2.0)
        @test _ARM_CALLS[] == (n > 0 ? 1 : 0)
        # Count expression nodes, not printed gensym widths. Increasing bound
        # data lengths must not replicate any emitted cell or branch body.
        nodes(ex) = ex isa Expr ? 1 + sum(nodes, ex.args; init = 0) : 0
        push!(sizes, nodes(code_expr(bound)))
    end
    @test all(==(first(sizes)), sizes)
    # A typed assignment may change the element type and thereby dispatch.
    # The producer's pre-conversion Int elements must not make the actual
    # vector returned after conversion look like a shared scalar.
    converted = prepare(_plate_alias_conversion)
    @test converted([1.0, 2.0, 3.0], [2]) ≈ sum([1.0, 2.0, 3.0] .* log.([2.0, 3.0, 4.0]))

    math = prepare(_plate_alias_math)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for x in (Float64[], [1.0, 2.0, 3.0])
        u = [log(2.0)]
        ad = prepare_ad(math, backend, x, u; active = :u)
        value, gradient = ad_value_and_gradient(ad, x, u)
        @test value ≈ sum(x) * only(u)
        @test gradient ≈ [sum(x)]
        value, gradient = ad_value_and_gradient(ad, x, [-Inf])
        @test value == -sum(x)
        @test gradient == [0.0]
    end
end

@testset "a shared plate branch is decided once per call" begin
    y = [0.5, -1.0, 2.0, 0.25, 1.5]
    mu = [0.1, 0.2, -0.3, 0.4, 0.0]
    k = prepare(_guarded_normal)
    for sigma in (1.3, 0.7, 0.0, -1.0, NaN, Inf, -Inf)
        @test k(y, mu, sigma) ≈ _reference_normal(y, mu, sigma) nans = true
    end
    @test k(y, mu, 1.3) isa Float64
    @test k(Float64[], Float64[], -1.0) == 0.0
    @test k(Float64[], Float64[], 1.0) == 0.0
    pointwise = prepare(_guarded_pointwise)
    @test pointwise(y, mu, 1.3) ≈ @. -0.5 * log(2π) - 0.5 * ((y - mu) / 1.3)^2 - log(1.3)
    @test pointwise(y, mu, -1.0) == fill(-Inf, length(y))
    @test pointwise(Float64[], Float64[], -1.0) == Float64[]
    @test pointwise(y, mu, 1.3) isa Vector{Float64}

    # Count the scale logarithm through the actual operation table. The
    # extracted plate program receives that operation as a positional input.
    counted = map(op -> op === log ? _counted_log : op, k.callables)
    for (obs, loc, sigma, calls) in ((y, mu, 1.3, 1), (y, mu, -1.0, 0),
                                     (Float64[], Float64[], 1.3, 0))
        _ARM_CALLS[] = 0
        @test k.f(k.constants, counted, obs, loc, sigma) == k(obs, loc, sigma)
        @test _ARM_CALLS[] == calls
    end
    # The emitted program also retains the per-cell fallback for a condition
    # whose compiled signature cannot prove safe sharing. The counted-log
    # checks above verify that this pure comparison still selects the shared arm.
    # The graph keeps the authored lazy branch; only the native loop changes.
    @test [(e.kind, e.depth) for e in recipe_inventory(k)
           if e.kind !== :ordinary] == [(:plate, 0)]

    x = [1.0, 2.0, 3.0, 4.0]
    for (s, calls, value) in ((2.0, 1, sum(x .* log(2.0))), (-1.0, 0, -Inf),
                              (0.0, 0, -Inf))
        _ARM_CALLS[] = 0
        @test prepare(_guarded_captured)(x, s) ≈ value
        @test _ARM_CALLS[] == calls
    end
    _ARM_CALLS[] = 0
    @test prepare(_guarded_captured)(Float64[], 2.0) == 0.0
    @test _ARM_CALLS[] == 0

    elseif_kernel = prepare(_guarded_elseif)
    for (s, value) in ((3.0, sum(x) * log(3.0)), (0.5, sum(x .+ log(0.5))),
                       (-2.0, -Inf))
        _ARM_CALLS[] = 0
        @test elseif_kernel(x, s) ≈ value
        @test _ARM_CALLS[] == (s > 0 ? 1 : 0)
    end

    throwing = prepare(_guarded_throwing)
    @test throwing(Float64[], -1.0) == 0.0
    @test_throws DomainError throwing(x, -1.0)
    _ARM_CALLS[] = 0
    @test throwing(x, 4.0) ≈ sum(x) * log(4.0)
    # Forced checks prevent proving the preceding input read nonthrowing.
    @test _ARM_CALLS[] == (Base.JLOptions().check_bounds == 1 ? length(x) : 1)

    lane = prepare(_lane_guard)
    _ARM_CALLS[] = 0
    @test lane([1.0, -2.0, 3.0], 0.5) ≈ [log(0.5), 2.0, 3.0 * log(0.5)]
    @test _ARM_CALLS[] == 1
    _ARM_CALLS[] = 0
    @test lane([-1.0, -2.0], 0.5) == [1.0, 2.0]
    @test _ARM_CALLS[] == 0
    lane_throwing = prepare(_lane_throwing)
    @test lane_throwing([-1.0, -2.0], -1.0) == 3.0
    @test_throws DomainError lane_throwing([-1.0, 2.0], -1.0)
    @test lane_throwing([-1.0, 4.0, 9.0], 4.0) == 1.0 + 26.0
end

@testset "a lane branch runs its arm's shared work at the first taking cell" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [1.0, -2.0, 3.0, 0.5]
    k = prepare(_lane_guard_total)
    for s in (0.5, 2.0)
        prepared = prepare_ad(k, backend, x, s; active = :s)
        value, gradient = ad_value_and_gradient(prepared, x, s)
        positive = filter(>(0), x)
        @test value ≈ sum(positive) * log(s) + 2.0
        @test gradient ≈ sum(positive) / s
        prepared = prepare_ad(k, backend, x, s; active = :x)
        value, gradient = ad_value_and_gradient(prepared, x, s)
        @test gradient ≈ [xi > 0 ? log(s) : -1.0 for xi in x]
    end
end

@testset "constructed endpoint arm shares work across taking lanes" begin
    x = [-2.0, 1.0, -3.0, 0.5, 4.0]
    k = prepare(_endpoint_law_plate)
    _ARM_CALLS[] = 0
    @test k(x, 2.0) ≈ 5.0 + 5.5log(2.0)
    @test _ARM_CALLS[] == 1
    _ARM_CALLS[] = 0
    @test k([-2.0, -3.0], -1.0) == 5.0
    @test _ARM_CALLS[] == 0
    _ARM_CALLS[] = 0
    @test k(Float64[], -1.0) == 0.0
    @test _ARM_CALLS[] == 0
    @test_throws DomainError k(x, -1.0)

    # The generated scalar assignment has no declared type, as in RKPPL's
    # synthesized distribution argument. Its inferred Number type still makes
    # the endpoint's scale shared.
    inferred = prepare(_endpoint_law_inferred)
    _ARM_CALLS[] = 0
    @test inferred(x, -1.0) ≈ 5.0 + 5.5log(2.0)
    @test _ARM_CALLS[] == 1

    math = prepare(_endpoint_law_math_plate)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    pb = prepare_ad(math, backend, x, 2.0; active = :scale)
    value, gradient = ad_value_and_gradient(pb, x, 2.0)
    @test value ≈ 5.0 + 5.5log(2.0)
    @test gradient ≈ 5.5 / 2.0

    with_plate_reverse() do
        k = prepare(_endpoint_law_math_plate)
        report = plate_reverse_report(k, 2)
        @test !isempty(report) && all(r -> last(r) == "rule", report)
        pb = prepare_ad(k, backend, x, 2.0; active = :scale)
        for (cells, scale) in ((x, 2.0), (Float64[], -1.0), ([-1.0, -3.0], -1.0))
            value, gradient = ad_value_and_gradient(pb, cells, scale)
            @test value ≈ sum(xi -> xi > 0 ? xi * log(scale) : -xi, cells; init = 0.0)
            @test gradient ≈ sum(xi -> xi > 0 ? xi / scale : 0.0, cells; init = 0.0)
        end
    end
end

# The branch on the row's own scale is a recipe of the cell's arm, as in a
# constructed law called behind a support test. Its arm's work over `nu` runs
# at the first cell that takes both arms, not in every cell.
@kernel _nested_law(nu::Float64, scale::Float64) = begin
    logpdf(x::Float64)::Float64 = scale > 0 ? x / scale * _counted_log(nu) : -1.0
end
@kernel _nested_arm_plate(x::Vector{Float64}, s::Vector{Float64}, nu::Float64) = begin
    cells = plate(x, s, nu) do xi, si, v
        xi > 0 ? _nested_law(v, 1.0 * si).logpdf(1.0 * xi) : -xi
    end
    total::Float64 = sum(cells)
end
# One level deeper, and the inner work reads the enclosing arm's own (`base`).
@kernel _deep_law(nu::Float64, scale::Float64) = begin
    logpdf(x::Float64)::Float64 = begin
        base::Float64 = exp(nu)
        scale > 0 ? (x < 3 ? x / scale * _counted_log(base + nu) + base : -base) : -1.0
    end
end
@kernel _deep_arm_plate(x::Vector{Float64}, s::Vector{Float64}, nu::Float64) = begin
    cells = plate(x, s, nu) do xi, si, v
        xi > 0 ? _deep_law(v, 1.0 * si).logpdf(1.0 * xi) : -xi
    end
    total::Float64 = sum(cells)
end
@kernel _deep_math_law(nu::Float64, scale::Float64) = begin
    logpdf(x::Float64)::Float64 = begin
        base::Float64 = exp(nu)
        scale > 0 ? (x < 3 ? x / scale * log(base + nu) + base : -base) : -1.0
    end
end
@kernel _deep_math_plate(x::Vector{Float64}, s::Vector{Float64}, nu::Float64) = begin
    cells = plate(x, s, nu) do xi, si, v
        xi > 0 ? _deep_math_law(v, 1.0 * si).logpdf(1.0 * xi) : -xi
    end
    total::Float64 = sum(cells)
end

@testset "a branch inside a lane arm runs its shared work at the first taking cell" begin
    x = [-2.0, 1.0, 2.5, 0.5, 4.0]
    s = [1.0, -1.0, 2.0, 0.5, 1.5]
    k = prepare(_nested_arm_plate)
    nested(x, s, nu) = sum(((xi, si),) -> xi > 0 ? (si > 0 ? xi / si * log(nu) : -1.0) : -xi,
                           zip(x, s); init = 0.0)
    _ARM_CALLS[] = 0
    @test k(x, s, 2.0) ≈ nested(x, s, 2.0)
    @test _ARM_CALLS[] == 1
    # No cell takes both arms: the work is not evaluated, so it cannot throw.
    for (xs, scales) in ((x, -abs.(s)), (-abs.(x), s), (Float64[], Float64[]),
                         ([1.0, -1.0], [-1.0, 1.0]))
        _ARM_CALLS[] = 0
        @test k(xs, scales, -1.0) == nested(xs, scales, 1.0)
        @test _ARM_CALLS[] == 0
    end
    @test_throws DomainError k(x, s, -1.0)

    deep = prepare(_deep_arm_plate)
    cell(xi, si, nu) = xi > 0 ? (si > 0 ?
        (xi < 3 ? xi / si * log(exp(nu) + nu) + exp(nu) : -exp(nu)) : -1.0) : -xi
    for (scales, calls) in ((s, 1), (-abs.(s), 0), ([1.0, -1.0, -1.0, -1.0, 1.0], 0))
        _ARM_CALLS[] = 0
        @test deep(x, scales, 0.3) ≈ sum(cell.(x, scales, 0.3))
        @test _ARM_CALLS[] == calls
    end

    # Ordinary and generated reverse agree with the analytic derivatives where
    # some, all or no cells take each arm.
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    slope(xi, si, nu) = xi > 0 && si > 0 ? (xi < 3 ?
        xi / si * (exp(nu) + 1) / (exp(nu) + nu) + exp(nu) : -exp(nu)) : 0.0
    scale_slope(xi, si, nu) = 0 < xi < 3 && si > 0 ? -xi / si^2 * log(exp(nu) + nu) : 0.0
    function check(k)
        pb = prepare_ad(k, backend, x, s, 0.3; active = (:s, :nu))
        for (xs, scales) in ((x, s), (x, abs.(s)), (x, -abs.(s)), (-abs.(x), s),
                             (fill(4.0, 5), abs.(s)))
            value, (ds, dnu) = ad_value_and_gradient(pb, xs, scales, 0.3)
            @test value ≈ sum(cell.(xs, scales, 0.3))
            @test ds ≈ scale_slope.(xs, scales, 0.3)
            @test dnu ≈ sum(slope.(xs, scales, 0.3)) atol = 1e-12
        end
    end
    check(prepare(_deep_math_plate))
    with_plate_reverse() do
        k = prepare(_deep_math_plate)
        report = plate_reverse_report(k, (2, 3))
        @test !isempty(report) && all(r -> last(r) == "rule", report)
        check(k)
    end
end

# The law's second argument is computed in the arm and can throw. Where it
# reads shared values alone it still runs before the law's shared work, once.
# Where it reads the row, that work must not move ahead of it.
@kernel _checked_law(nu::Float64, shift::Float64) = begin
    normalizer::Float64 = _counted_log(nu)
    logpdf(x::Float64)::Float64 = x * normalizer + shift
end
@kernel _shared_argument_plate(x::Vector{Float64}, s::Vector{Float64}, nu::Float64, w::Float64) = begin
    cells = plate(x, s, nu, w) do xi, si, v, wi
        xi > 0 ? (si > 0 ? _checked_law(v, log(wi)).logpdf(1.0 * xi) : -1.0) : -xi
    end
    total::Float64 = sum(cells)
end
@kernel _row_argument_plate(x::Vector{Float64}, s::Vector{Float64}, nu::Float64) = begin
    cells = plate(x, s, nu) do xi, si, v
        xi > 0 ? _checked_law(v, log(si)).logpdf(1.0 * xi) : -xi
    end
    total::Float64 = sum(cells)
end

@testset "a lane arm's computed arguments still run before the body they enter" begin
    x, s = [-2.0, 1.0, 2.5, 0.5], [1.0, -1.0, 2.0, 0.5]
    k = prepare(_shared_argument_plate)
    _ARM_CALLS[] = 0
    @test k(x, s, 2.0, 3.0) ≈ 2.0 - 1.0 + 3.0log(2.0) + 2log(3.0)
    @test _ARM_CALLS[] == 1
    _ARM_CALLS[] = 0
    @test_throws DomainError k(x, s, 2.0, -3.0)
    @test _ARM_CALLS[] == 0
    @test k(x, -abs.(s), 2.0, -3.0) == 2.0 - 3.0

    row = prepare(_row_argument_plate)
    @test row(x, abs.(s), 2.0) ≈ 2.0 + 4.0log(2.0) + sum(log, abs.(s[2:4]))
    _ARM_CALLS[] = 0
    @test_throws DomainError row(x, s, 2.0)
    @test _ARM_CALLS[] == 0
end

# RKPPL's form of a likelihood behind a support test. Each law tests its own
# parameters again, so its normalizer is work of a nested arm.
@kernel _student_rows(nu::Float64, s::Vector{Float64}, y::Vector{Float64}) = begin
    terms = plate(y, s, Ref(nu)) do x, c, v
        (c > 0) & (v > 0) ? student_t(v, 0.0, 1.0 * c).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
@kernel _beta_prime_rows(a::Float64, b::Float64, y::Vector{Float64}) = begin
    terms = plate(y, Ref(a), Ref(b)) do x, v, w
        x > 0 ? beta_prime(v, w).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end
@kernel _f_rows(a::Float64, b::Float64, y::Vector{Float64}) = begin
    terms = plate(y, Ref(a), Ref(b)) do x, v, w
        x > 0 ? f_dist(v, w).logpdf(1.0 * x) : -Inf
    end
    total = sum(terms)
end

# The source names of the values a program computes at the first cell that
# takes an arm (`_native_plate_inline_arm`), without their gensym spelling.
function _first_use_names!(names, node)
    node isa ReactiveKernels._PlateProgram && return _first_use_names!(names, node.ast)
    node isa Expr || return names
    if Meta.isexpr(node, :if, 2) && Meta.isexpr(node.args[2], :block)
        flag = last(node.args[2].args)
        if Meta.isexpr(flag, :(=), 2) && occursin("arm_ready", string(flag.args[1]))
            for s in node.args[2].args[1:end-1]
                Meta.isexpr(s, :(=), 2) && push!(names, string(s.args[1]))
            end
        end
    end
    foreach(arg -> _first_use_names!(names, arg), node.args)
    names
end

@testset "a law's normalizer stays out of the rows it is shared by" begin
    y, s = [0.4, 1.3, 2.1, 0.7], [0.5, 1.5, 0.8, 2.0]
    for (spec, args, normalizer, density) in (
            (_student_rows, (4.3, s, y), "log_normalizer",
             (yi, si) -> student_t(4.3, 0.0, si).logpdf(yi)),
            (_beta_prime_rows, (2.3, 1.9, y), "log_beta",
             (yi, _) -> beta_prime(2.3, 1.9).logpdf(yi)),
            (_f_rows, (4.3, 5.9, y), "log_beta",
             (yi, _) -> f_dist(4.3, 5.9).logpdf(yi)))
        k = prepare(spec)
        @test any(contains(normalizer), _first_use_names!(String[], code_expr(k)))
        @test k(args...) ≈ sum(density.(y, s))
    end
end

# Laws whose degrees of freedom are data or written, with a written scale: the
# law's own check of that scale must not keep its normalizer in the rows.
@kernel _student_prior(x::Vector{Float64}, nu::Float64) = begin
    terms = plate(x, Ref(nu)) do xi, v
        student_t(v, 0.0, 1.0).logpdf(xi)
    end
    total = sum(terms)
end
@kernel _student_prior_off(x::Vector{Float64}, nu::Float64) = begin
    terms = plate(x, Ref(nu)) do xi, v
        student_t(v, 0.0, -1.0).logpdf(xi)
    end
    total = sum(terms)
end
@kernel _student_written(x::Vector{Float64}, m::Float64) = begin
    terms = plate(x, Ref(m)) do xi, mi
        student_t(4.0, mi, 0.2).logpdf(xi)
    end
    total = sum(terms)
end

@testset "a law over fixed parameters prepares its normalizer" begin
    RK = ReactiveKernels
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [0.4, -1.3, 2.1]
    # The density at zero is the normalizer alone: 2 / (pi * sqrt(3)) for three
    # degrees of freedom and 3 / 8 for four.
    log3, log4 = log(2 / (pi * sqrt(3))), log(3 / 8)
    prepared(k) = Any[r.op.value for r in k.plan.recipes if r.op isa RK._BoundConstant]
    reference(x, nu, normalizer) = sum(xi -> normalizer - (nu + 1) / 2 * log1p(xi^2 / nu), x)
    k = prepare(_student_prior; bound = (; nu = 3.0), want = :total)
    @test any(v -> v isa Float64 && v ≈ log3, prepared(k))
    @test k(x) ≈ reference(x, 3.0, log3)
    value, gradient = ad_value_and_gradient(prepare_ad(k, backend, x; active = :x), x)
    @test value ≈ reference(x, 3.0, log3)
    @test gradient ≈ -4 .* x ./ (3 .+ x .^ 2)
    k = prepare(_student_written; bound = (; x), want = :total)
    @test any(v -> v isa Float64 && v ≈ log4, prepared(k))
    z = (x .- 0.3) ./ 0.2
    @test k(0.3) ≈ reference(z, 4.0, log4) - 3log(0.2)
    value, gradient = ad_value_and_gradient(prepare_ad(k, backend, 0.3; active = :m), 0.3)
    @test gradient ≈ sum(5 .* z ./ (4 .+ z .^ 2)) / 0.2
    # An invalid parameter keeps the law's value and its zero slope.
    for (spec, nu) in ((_student_prior, -3.0), (_student_prior, 0.0),
                       (_student_prior, NaN), (_student_prior_off, 3.0))
        k = prepare(spec; bound = (; nu), want = :total)
        value, gradient = ad_value_and_gradient(prepare_ad(k, backend, x; active = :x), x)
        @test value == k(x) == -Inf
        @test iszero(gradient)
    end
end

@testset "bound data and native Reverse through a shared plate branch" begin
    y = [0.5, -1.0, 2.0, 0.25, 1.5]
    mu = [0.1, 0.2, -0.3, 0.4, 0.0]
    bound = prepare(_guarded_normal; have = (:y, :mu, :sigma), want = :total,
                    bound = (; y))
    @test bound(mu, 1.3) ≈ _reference_normal(y, mu, 1.3)
    @test bound(mu, -1.0) == -Inf

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    k = prepare(_guarded_normal)
    for sigma in (1.3, 0.4)
        z = (y .- mu) ./ sigma
        prepared = prepare_ad(k, backend, y, mu, sigma; active = :sigma)
        value, gradient = ad_value_and_gradient(prepared, y, mu, sigma)
        @test value ≈ _reference_normal(y, mu, sigma)
        @test gradient ≈ sum(z .^ 2 ./ sigma .- 1 / sigma)
        prepared = prepare_ad(k, backend, y, mu, sigma; active = :mu)
        value, gradient = ad_value_and_gradient(prepared, y, mu, sigma)
        @test gradient ≈ z ./ sigma
    end
    prepared = prepare_ad(k, backend, y, mu, -1.0; active = :sigma)
    value, gradient = ad_value_and_gradient(prepared, y, mu, -1.0)
    @test value == -Inf
    @test gradient == 0.0
end

# A branch inside an arm is taken over the arm's own source, not the whole branch's.
@kernel nested_below_shared(q::Vector{Float64}, b::Float64, on::Bool) = begin
    # A bare name in the inner arm, an inner `elseif`, an inner `&&`, and the inner
    # branch in the other arm.
    x = plate(q) do a
        on ? (a > 2 ? a : b) : 2a
    end
    y = plate(q) do a
        on ? 2a : (a > 4 ? a : a > 2 ? b : -a)
    end
    z = plate(q) do a
        on ? (a > 2 && b > 0) : a > 4
    end
end
@testset "a branch below a shared branch" begin
    k = prepare(nested_below_shared; want = (:x, :y, :z))
    q, b = [1.0, 3.0, 5.0], 10.0
    @test k(q, b, true) == ([10.0, 3.0, 5.0], [2.0, 6.0, 10.0], [false, true, true])
    @test k(q, b, false) == ([2.0, 6.0, 10.0], [-1.0, 10.0, 5.0], [false, false, true])
end

end
