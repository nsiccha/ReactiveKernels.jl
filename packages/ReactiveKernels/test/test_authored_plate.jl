using ReactiveKernels
using LogExpFunctions: log1pexp
using Test

isdefined(@__MODULE__, :AuthoredPlateChains) ||
    include("fixtures/authored_plate_chains.jl")

@testset "Demand-driven authored plate chains" begin
    C = AuthoredPlateChains
    q = [0.7]
    x = collect(range(-1.0, 1.0; length = 4096))
    y = fill(0.3, length(x))
    p = plan(C.chain)
    recipes = copy(p.recipes)
    kernel = prepare(p)
    reference = prepare(C.flat)
    @test kernel(q, x, y) == reference(q, x, y)
    @test kernel.plan === p
    @test p.recipes == recipes
    @test count(r -> r.op isa ReactiveKernels._AuthoredPlateOp, p.recipes) == 2
    @test !occursin("similar", string(code_expr(kernel)))
    # The cell recipe's operation is the fused source over its two formals.
    @test last(kernel.lowered_recipes).op(0.2, 0.7) == -0.5 * (0.2 - 0.7)^2
    C.allocated(kernel, q, x, y)
    @test C.allocated(kernel, q, x, y) == 0
    @test kernel(q, Float64[], Float64[]) == 0.0
    @test_throws DimensionMismatch kernel(q, x, y[1:2])

    mu = x .* only(q)
    pw = -0.5 .* (mu .- y).^2
    @test prepare(C.chain; want = :mu)(q, x, y) == mu
    @test prepare(C.chain; want = :pointwise)(q, x, y) == pw
    both = prepare(C.chain; want = (:mu, :pointwise, :total))
    # A total-only plate sums its cells in a `@simd` loop, which may
    # reassociate; with `pointwise` wanted, the total sums the stored cells in
    # order. The two agree to rounding, and bitwise only where the fused loop
    # does not vectorize.
    both_mu, both_pw, both_total = both(q, x, y)
    @test (both_mu, both_pw) == (mu, pw)
    @test both_total ≈ kernel(q, x, y) rtol = 1e-14
    shared = prepare(C.chain; want = (:total, :extra))
    # A loop of its own again, which can use the processor's vectors otherwise.
    @test first(shared(q, x, y)) ≈ kernel(q, x, y) rtol = 1e-14
    @test last(shared(q, x, y)) ≈ sum(mu) atol = 1e-10
    @test occursin("similar", string(code_expr(shared)))
    cut = prepare(C.chain; have = (:mu, :y), want = :total)
    @test cut(mu, y) ≈ kernel(q, x, y) rtol = 1e-14
    bound = prepare(C.chain; bound = (; x, y))
    @test bound(q) == kernel(q, x, y)
    @test !occursin("similar", string(code_expr(bound)))

    multi = prepare(C.multidimensional)
    a = reshape([1.0, 2.0, 3.0], 3, 1)
    b = reshape([0.5, 1.0], 1, 2)
    observations = fill(0.2, 3, 2)
    scales = reshape([2.0, 3.0], 1, 2)
    @test multi(a, b, observations, scales) ≈
        sum(((a .+ b) .- observations) .* log.(scales))
    # A scalar producer has Julia's zero-axis broadcast result, which the
    # following plate broadcasts against its own vector domain.
    @test multi(1.0, 2.0, y, 2.0) ≈ sum(((1.0 .+ 2.0) .- y) .* log.(2.0))
    @test_throws DimensionMismatch multi(ones(2), ones(3), y, 2.0)
    @test multi(zeros(0, 1), ones(1, 2), zeros(0, 2), 2.0) == 0.0
    repeated = prepare(C.repeated)
    @test repeated(x, 2.0) ≈ sum(4 .* x) atol = 1e-10
    # Its untyped producer may return a collection from a zero-axis domain.
    # Keep the original runtime plate boundaries until that domain is proved.
    @test occursin("CartesianIndices", string(code_expr(repeated)))
    atomic = prepare(C.atomic)
    @test atomic(x, y) ≈ sum(y .+ sum(abs2, x))
    @test occursin("similar", string(code_expr(atomic)))
    unused = prepare(C.unused_axis)
    @test unused(x, y) ≈ sum(1 .+ y)
    @test unused(1.0, y) ≈ sum(1.0 .+ y)
    @test_throws DimensionMismatch unused(ones(2), y)
end

# Generated kernels call this helper at run time. Collected in a `Vector{Any}`,
# its tuple did not infer: each call dispatched and allocated, and native Enzyme
# refused the gradient of a plate that runs as a call of its own
# (test_nonallocating_inactive_plate_ad.jl).
@testset "a plate call's argument tuple infers for any operand count" begin
    arguments(args) = ReactiveKernels._authored_plate_arguments(Val((2,)), args...)
    for args in (([1.0], [2.0]), ntuple(i -> isodd(i) ? [1.0] : [i], 34))
        wrapped = @inferred arguments(args)
        @test length(wrapped) == length(args)
        @test wrapped[1] === args[1] && wrapped[2][] === args[2]
    end
end

@testset "authored plate chain: bound data with only Ref-atomic array HAVE" begin
    C = AuthoredPlateChains
    q = [0.7, -0.3]
    x = collect(range(-1.0, 1.0; length = 8))
    y = fill(0.3, length(x))
    middle = 2 .* x .+ q[1]
    pointwise = y .+ middle .^ 2 .+ q[2] .* middle
    ref = sum(pointwise)

    unbound = prepare(C.ref_atomic_chain)
    @test unbound(q, x, y) ≈ ref

    # Binding the raw-data axis arrays must NOT remove the runtime backend
    # marker: `q` is still an active array HAVE even though it is captured
    # atomically, so `prepare(...; bound = (; x, y))` must succeed (it used to
    # throw "an embedded plate requires an array-valued HAVE port").
    bound = prepare(C.ref_atomic_chain; bound = (; x, y))
    @test bound(q) ≈ ref
    @test bound(q) == unbound(q, x, y)
    @test bound.f isa ReactiveKernels._ArrayFunction

    # A demanded intermediate keeps its materialization boundary and stays
    # bound/unbound consistent.
    bound_mid = prepare(C.ref_atomic_chain; want = :middle, bound = (; x, y))
    @test bound_mid(q) == middle
end

@testset "embedded prepared plate: bound axis with untyped live array HAVE" begin
    C = AuthoredPlateChains
    schedule = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]   # nobs = 6 plate-axis rows
    dose = [0.5, 1.5, 2.5]                        # ndoses = 3 ≠ nobs
    plan_axis = collect(1.0:length(schedule))
    ref = 2 .* plan_axis .+ dose[1]

    # Untyped (`Any`) live dose port with a bound schedule-derived axis. This
    # used to throw "an embedded plate requires an array-valued HAVE port in
    # the outer kernel" because the fallback marker search only admitted
    # array-TYPED ports.
    outer = C.embedded_dose_outer_graph()
    unbound = prepare(outer.graph; have = (outer.schedule, outer.dose),
                      want = outer.result)
    @test unbound(schedule, dose) ≈ ref
    bound = prepare(outer.graph; have = (outer.schedule, outer.dose),
                    want = outer.result, bound = [outer.schedule => schedule])
    @test bound.f isa ReactiveKernels._ArrayFunction
    got = bound(dose)
    @test got ≈ ref
    # The plate axis is the bound nobs plan, never the ndoses live dose extent.
    @test length(got) == length(schedule)
    # The live dose dependence is real: changed doses change the result.
    @test bound(dose .+ 1.0) ≈ 2 .* plan_axis .+ (dose[1] + 1.0)
    @test !(bound(dose .+ 1.0) ≈ got)

    # A typed dose port prepares the same way.
    touter = C.embedded_dose_outer_graph(; dose_type = Vector{Float64})
    tbound = prepare(touter.graph; have = (touter.schedule, touter.dose),
                     want = touter.result,
                     bound = [touter.schedule => schedule])
    @test tbound.f isa ReactiveKernels._ArrayFunction
    @test tbound(dose) ≈ ref

    # The axis is already bound. A scalar live port keeps the bound axis.
    souter = C.embedded_dose_outer_graph(; dose_type = Float64)
    sbound = prepare(
        souter.graph; have = (souter.schedule, souter.dose),
        want = souter.result, bound = [souter.schedule => schedule])
    @test sbound(0.5) ≈ 2 .* plan_axis .+ 0.5
end

@kernel authored_standard_normal() = begin
    logpdf(z::Float64)::Float64 = -0.5 * log(2π) - 0.5 * z^2
end

@kernel authored_standard_cauchy() = begin
    logpdf(z::Float64)::Float64 = -log(π) - log1p(z^2)
end

@kernel authored_location_scale(standard, location::Float64, scale::Float64) = begin
    log_scale::Float64 = log(scale)
    @recipe scale::Float64 = exp(log_scale)
    standardized(x::Float64)::Float64 = (x - location) / scale

    logpdf(x::Float64)::Float64 = begin
        z::Float64 = standardized(x)
        standard.logpdf(z) - log_scale
    end
end


@kernel authored_normal = authored_location_scale(authored_standard_normal)
@kernel authored_cauchy = authored_location_scale(authored_standard_cauchy)

@kernel authored_vector_location(location::Vector{Float64}) = begin
    logpdf(x::Vector{Float64})::Float64 =
        -0.5 * sum(abs2, x .- location)
end

const _AUTHORED_PLATE_SCALE_CALLS = Ref(0)
_authored_plate_counted_log(scale) =
    (_AUTHORED_PLATE_SCALE_CALLS[] += 1; log(scale))

# This helper is a transparent RK graph. Its leaf operation is an ordinary
# opaque Julia callable, which carries the normal RK pure-recipe contract.
@kernel authored_counted_scale(scale) = begin
    log_scale::Float64 = _authored_plate_counted_log(scale)
    return log_scale
end

@kernel authored_axis_loglik(x, location, scale) = begin
    pointwise = plate(x, location, scale) do xi, li, si
        log_scale::Float64 = authored_counted_scale(si)
        residual::Float64 = xi - li
        logpdf::Float64 =
            -0.5 * log(2π) - log_scale - 0.5 * (residual / si)^2
        return logpdf
    end
    return sum(pointwise)
end

@kernel authored_normal_loglik(x::Vector{Float64}, location, scale) = begin
    pointwise = plate(x, location, scale) do xi, li, si
        authored_normal(li, si).logpdf(xi)
    end
    return sum(pointwise)
end

@kernel authored_normal_both_loglik(x, location, scale, log_scale) = begin
    pointwise = plate(x, location, scale, log_scale) do xi, li, si, log_si
        authored_normal(;
            location = li, scale = si, log_scale = log_si).logpdf(xi)
    end
    return sum(pointwise)
end

@kernel authored_eight_schools_prior(
        θ::Vector{Float64}, μ::Float64, τ::Float64, log_τ::Float64) = begin
    μ_prior::Float64 = authored_normal(0.0, 5.0).logpdf(μ)
    τ_cauchy::Float64 = authored_cauchy(;
        location = 0.0, scale = τ, log_scale = log_τ).logpdf(τ)
    effects_pointwise = plate(θ, μ, τ, log_τ) do θj, μj, τj, log_τj
        authored_normal(;
            location = μj, scale = τj, log_scale = log_τj).logpdf(θj)
    end
    prior::Float64 = μ_prior + τ_cauchy + sum(effects_pointwise)
    return prior
end

@kernel authored_namedtuple_eight_schools_prior(parameters) = begin
    μ::Float64 = parameters.μ
    τ::Float64 = parameters.τ
    θ::AbstractVector{Float64} = parameters.θ
    log_τ::Float64 = log(τ)
    μ_prior::Float64 = authored_normal(0.0, 5.0).logpdf(μ)
    τ_cauchy::Float64 = authored_cauchy(0.0, 5.0).logpdf(τ)
    τ_prior::Float64 = log(2.0) + τ_cauchy
    effects_pointwise = plate(θ, μ, τ, log_τ) do θj, μj, τj, log_τj
        authored_normal(;
            location = μj, scale = τj, log_scale = log_τj).logpdf(θj)
    end
    prior::Float64 = μ_prior + τ_prior + sum(effects_pointwise)
    return prior
end

@kernel authored_namedtuple_observed_loglik(
        parameters, observations, observation_scales) = begin
    μ::Float64 = parameters.μ
    pointwise = plate(μ, observations, observation_scales) do μj, xj, sj
        authored_normal(μj, sj).logpdf(xj)
    end
    return sum(pointwise)
end

@kernel untyped_authored_normal_loglik(x, location, scale) = begin
    pointwise = plate(x, location, scale) do xi, li, si
        authored_normal(li, si).logpdf(xi)
    end
    return sum(pointwise)
end

# The endpoint METHOD argument accepts a computed expression, exactly as the
# constructor arguments (mean/scale) already do. `.logpdf(log(wi))` lowers to
# the same graph as precomputing `log_w` in a transformed-data node and passing
# the bare port, so a log-response likelihood need not be split off the plate.
@kernel authored_transformed_response_loglik(
        w::Vector{Float64}, location, scale) = begin
    pointwise = plate(w, location, scale) do wi, li, si
        authored_normal(li, si).logpdf(log(wi))
    end
    return sum(pointwise)
end

@kernel authored_cauchy_loglik(x::Vector{Float64}, location, scale) = begin
    pointwise = plate(x, location, scale) do xi, li, si
        authored_cauchy(li, si).logpdf(xi)
    end
    return sum(pointwise)
end

@kernel authored_vector_loglik(
        x::Vector{Vector{Float64}}, location::Vector{Float64}) = begin
    pointwise = plate(x, Ref(location)) do xi, li
        authored_vector_location(li).logpdf(xi)
    end
    return sum(pointwise)
end


@kernel untyped_authored_vector_loglik(x, location) = begin
    pointwise = plate(x, Ref(location)) do xi, li
        authored_vector_location(li).logpdf(xi)
    end
    return sum(pointwise)
end

@kernel authored_eachcol_sum(matrix, offsets) = begin
    pointwise = plate(eachcol(matrix), offsets) do column, offset
        value::Float64 = sum(column) + offset
        return value
    end
    return sum(pointwise)
end

@kernel authored_eachrow_derived_sum(matrix, offsets) = begin
    pointwise = plate(eachrow(matrix), offsets .+ 1.0) do row, offset
        value::Float64 = sum(row) + offset
        return value
    end
    return sum(pointwise)
end

@kernel authored_ref_derived_sum(x, offsets) = begin
    pointwise = plate(x, Ref(offsets .+ 1.0)) do value, atomic_offsets
        result::Float64 = value + sum(atomic_offsets)
        return result
    end
    return sum(pointwise)
end

_authored_logsumexp(values) = log(sum(exp, values))

@kernel authored_categorical_logit(logits::AbstractVector{Float64}) = begin
    logpdf(observed::Int)::Float64 =
        logits[observed] - _authored_logsumexp(logits)
end

@kernel authored_eachcol_categorical(logits, observed) = begin
    pointwise = plate(eachcol(logits), observed) do column, value
        authored_categorical_logit(column).logpdf(value)
    end
    return sum(pointwise)
end

@kernel authored_vcat_normal(W, b) = begin
    pointwise = plate(vcat(vec(W), b)) do coefficient
        authored_normal(0.0, 1.0).logpdf(coefficient)
    end
    return sum(pointwise)
end

@kernel authored_implicit_typed_plate(x::Vector{Float64}) = begin
    terms = plate(x) do value
        squared::Float64 = value * value
        squared
    end
    total::Float64 = sum(terms)
end

@kernel authored_implicit_untyped_plate(x::Vector{Float64}) = begin
    terms = plate(x) do value
        squared = value * value
        squared
    end
    total::Float64 = sum(terms)
end

@kernel authored_implicit_assignment_plate(x::Vector{Float64}) = begin
    terms = plate(x) do value
        squared::Float64 = value * value
    end
    total::Float64 = sum(terms)
end

# Identity/passthrough cell: the body is the bare loop variable, so the plate's
# distinguished result names an input rather than a recipe output.
@kernel authored_identity_plate(x::Vector{Float64}) = begin
    terms = plate(x) do value
        value
    end
    total::Float64 = sum(terms)
end

# The reporter's exact shape (snag identity-plate-o): an identity plate over
# another plate's output, exposing a passthrough/generated-quantity node.
@kernel authored_identity_over_plate(x::Vector{Float64}) = begin
    mu = plate(x) do value
        doubled::Float64 = 2.0 * value
        doubled
    end
    expected = plate(mu) do m
        m
    end
    total::Float64 = sum(expected)
end

_authored_plate_normal(x, location, scale) =
    -0.5 * log(2π) - log(scale) - 0.5 * ((x - location) / scale)^2
_authored_plate_cauchy(x, location, scale) =
    -log(π) - log(scale) - log1p(((x - location) / scale)^2)

function _authored_plate_allocated(kernel, a, b, c)
    kernel(a, b, c)
    @allocated kernel(a, b, c)
end

_authored_plate_steady_allocated(kernel, a, b, c) =
    @allocated kernel(a, b, c)

function _authored_plate_head_count(node, head)
    node isa ReactiveKernels._PlateProgram && return _authored_plate_head_count(node.ast, head)
    node isa Expr || return 0
    (node.head === head ? 1 : 0) +
        sum(_authored_plate_head_count(child, head) for child in node.args)
end

# The `if` statements that select a plate's variant from its arguments' runtime
# types: `isconcretetype(T) && T <: D` for each authored check of the cell.
function _authored_plate_type_guards(node)
    node isa ReactiveKernels._PlateProgram && return _authored_plate_type_guards(node.ast)
    node isa Expr || return Expr[]
    node.head === :if && length(node.args) == 3 &&
        occursin("isconcretetype", string(node.args[1])) && return Expr[node]
    reduce(vcat, (_authored_plate_type_guards(child) for child in node.args); init = Expr[])
end

# One cell loop per variant of the plate. A plate whose authored checks its
# declared argument types prove runs one loop. Otherwise, since RK 0.1.448
# (`62886a60c`, CHANGELOG 0.1.447: "Native plate lowering can select a
# dimensional loop from runtime type evidence while retaining a checked
# fallback"), its types select at run time between a loop without the checks
# and the checked loop: one loop in each arm of that guard, and no other.
#
# A summed plate also has one loop for arguments that all have its axes, read
# at the cell's own index, and one that broadcasts them (`_plate_spans_axis`),
# and one that adds what the cells share once, before the one that adds it in
# every cell where that total is not finite (`summed_plate_factors.jl`).
function _authored_plate_one_loop_per_variant(ast)
    guards = _authored_plate_type_guards(ast)
    isempty(guards) && return _authored_plate_loops(ast) == 1
    length(guards) == 1 || return false
    _, fast, checked = only(guards).args
    _authored_plate_loops(fast) == 1 && _authored_plate_loops(checked) == 1 &&
        _authored_plate_loops(ast) == 2
end
# The loops of `node`, counting the two of such a choice as one.
function _authored_plate_loops(node)
    node isa ReactiveKernels._PlateProgram && return _authored_plate_loops(node.ast)
    node isa Expr || return 0
    if node.head === :if && length(node.args) == 3 &&
            occursin("_plate_spans_axis", string(node.args[1]))
        loops = _authored_plate_loops.(node.args[2:3])
        return loops == [1, 1] ? 1 : sum(loops)
    end
    if node.head === :if && length(node.args) == 2 &&
            occursin(r"^!\(?var\".*#factored\"\)?$", string(node.args[1]))
        # The fallback of the shared total, whose own loops are counted there.
        _authored_plate_loops(node.args[2]) <= 1 && return 0
    end
    (node.head === :for) + sum(_authored_plate_loops, node.args; init = 0)
end

@testset "authored plate block: implicit multi-statement result" begin
    values = [1.0, 2.0, 3.0]
    expected = values .^ 2

    for spec in (authored_implicit_typed_plate,
                 authored_implicit_untyped_plate,
                 authored_implicit_assignment_plate)
        scalar_plan = plate_body(first(plan(spec).recipes))
        @test [value.name for value in scalar_plan.have] == [:value]
        @test [value.name for value in scalar_plan.want] == [:squared]
        @test [only(recipe.outputs).name for recipe in scalar_plan.recipes] ==
              [:squared]

        total = prepare(spec; have = (:x,), want = :total)
        pointwise = prepare(extract(spec; have = (:x,), want = :terms))
        @test total(values) == sum(expected)
        @test pointwise(values) == expected
        # A materialized cell must produce a concrete container, never a boxed
        # `Vector{Any}` — an untyped cell (metadata result type `Any`) is
        # narrowed to its element type (snag untyped-plate-ce).
        @test pointwise(values) isa Vector{Float64}
    end
end

@testset "authored plate block: identity/passthrough cell" begin
    values = [1.0, 2.0, 3.0]

    # A cell whose body is the bare loop variable names an input as its
    # distinguished result. That result id equals a HAVE id and is absent from
    # the recipe-output `locals`, which previously threw
    # `KeyError` in `_lower_authored_plate_native!` (snag identity-plate-o).
    scalar_plan = plate_body(first(plan(authored_identity_plate).recipes))
    @test [value.name for value in scalar_plan.have] == [:value]
    @test isempty(scalar_plan.recipes)
    # The root cause: the distinguished result canonicalizes to the same value as
    # the sole input, so it never appears among the recipe-output locals.
    @test ReactiveKernels.canon_id(scalar_plan.graph, only(scalar_plan.want).id) ==
          ReactiveKernels.canon_id(scalar_plan.graph, only(scalar_plan.have).id)

    total = prepare(authored_identity_plate; have = (:x,), want = :total)
    pointwise = prepare(
        extract(authored_identity_plate; have = (:x,), want = :terms))
    @test pointwise(values) == values
    @test total(values) == sum(values)

    # The reporter's exact shape: an identity plate over another plate's output.
    doubled = 2.0 .* values
    over_pointwise = prepare(
        extract(authored_identity_over_plate; have = (:x,), want = :expected))
    over_total = prepare(
        authored_identity_over_plate; have = (:x,), want = :total)
    @test over_pointwise(values) == doubled
    @test over_total(values) == sum(doubled)
end

@testset "authored plate block: transparent distribution log-likelihood" begin
    xs = [-1.2, -0.1, 0.7, 1.8]
    location = 0.3
    scale = 1.2

    total_plan = plan(authored_normal_loglik)
    pointwise_spec = extract(authored_normal_loglik; want = :pointwise)
    both_spec = extract(authored_normal_loglik;
                        want = (:pointwise, :__return__))
    pointwise_plan = plan(pointwise_spec)
    both_plan = plan(both_spec)

    @test keys(authored_normal_loglik) ==
        (:x, :location, :scale, :pointwise, :__return__)
    @test only(outputs(authored_normal_loglik)).name === :__return__
    @test length(total_plan.recipes) == 2
    @test length(pointwise_plan.recipes) == 1
    @test length(both_plan.recipes) == 2
    @test count(recipe -> recipe.source isa Expr && recipe.source.head === :do,
                authored_normal_loglik.graph.recipes) == 1
    @test count(recipe -> recipe.source == :(sum(pointwise)),
                authored_normal_loglik.graph.recipes) == 1

    plate_recipe = first(total_plan.recipes)
    scalar_plan = plate_body(plate_recipe)
    scalar_names = Symbol[output.name for recipe in scalar_plan.recipes
                          for output in recipe.outputs]
    @test :log_scale in scalar_names
    @test :standardized in scalar_names
    @test Symbol("standard.logpdf") in scalar_names
    @test :logpdf in scalar_names
    @test occursin("standard.logpdf", dot_source(total_plan))

    total = prepare(authored_normal_loglik)
    pointwise = prepare(pointwise_spec)
    both = prepare(both_spec)
    reference = [_authored_plate_normal(x, location, scale) for x in xs]

    untyped_total = prepare(untyped_authored_normal_loglik)
    @test untyped_total.f isa ReactiveKernels._ArrayFunction
    @test untyped_total(xs, location, scale) ≈ sum(reference)
    @test _authored_plate_allocated(
        untyped_total, xs, location, scale) == 0

    parameters = (; μ = location, τ = scale, θ = xs)
    constrained_prior = prepare(
        authored_namedtuple_eight_schools_prior;
        have = :parameters, want = :prior)
    constrained_reference =
        _authored_plate_normal(location, 0.0, 5.0) +
        log(2.0) + _authored_plate_cauchy(scale, 0.0, 5.0) +
        sum(_authored_plate_normal(value, location, scale) for value in xs)
    @test constrained_prior.f isa ReactiveKernels._ArrayFunction
    @test constrained_prior(parameters) ≈ constrained_reference

    scalar_parameters = (; μ = location)
    observed_scales = fill(scale, length(xs))
    observed_total = prepare(authored_namedtuple_observed_loglik)
    observed_pointwise = prepare(extract(
        authored_namedtuple_observed_loglik; want = :pointwise))
    @test observed_total.f isa ReactiveKernels._ArrayFunction
    @test observed_total(scalar_parameters, xs, observed_scales) ≈ sum(
        _authored_plate_normal(xs[i], location, observed_scales[i])
        for i in eachindex(xs))
    observed_pointwise_text = string(code_expr(observed_pointwise))
    @test findfirst("Base.broadcastable", observed_pointwise_text) <
          findfirst("similar", observed_pointwise_text)
    @test_throws DimensionMismatch observed_pointwise(
        scalar_parameters, xs, observed_scales[1:3])

    # Positional KernelSpec application requests the distinguished return.
    @test authored_normal_loglik(xs, location, scale) ≈ sum(reference)
    @test total(xs, location, scale) ≈ sum(reference)
    @test pointwise(xs, location, scale) ≈ reference
    @test both(xs, location, scale) == (pointwise(xs, location, scale),
                                       total(xs, location, scale))

    raw_ast = lower(total_plan)
    raw_callables = Tuple(recipe.op for recipe in total_plan.recipes)
    raw_constants = map(_ -> nothing, raw_callables)
    @test ReactiveKernels.compile(raw_ast)(raw_constants, raw_callables, xs, location, scale) ≈
        sum(reference)

    total_ast = code_expr(total)
    pointwise_ast = code_expr(pointwise)
    both_ast = code_expr(both)
    @test _authored_plate_one_loop_per_variant(total_ast)
    @test _authored_plate_one_loop_per_variant(pointwise_ast)
    @test _authored_plate_one_loop_per_variant(both_ast)
    @test !occursin("similar", string(total_ast))
    @test occursin("similar", string(pointwise_ast))
    @test occursin("similar", string(both_ast))
    # The first recipe statement: its source inlined (locals named from the
    # recipe position, `#op`) or its call through the callables table.
    first_recipe_mention(text) = minimum(first(r) for r in
        (findfirst("#op", text), findfirst("__callables__[", text)) if r !== nothing)
    native_text = string(total_ast)
    @test first(findfirst("Base.broadcastable", native_text)) <
          first_recipe_mention(native_text)
    for materializing_ast in (pointwise_ast, both_ast)
        materializing_text = string(materializing_ast)
        @test findfirst("Base.broadcastable", materializing_text) <
              findfirst("similar", materializing_text)
        @test first(findfirst("Base.broadcastable", materializing_text)) <
              first_recipe_mention(materializing_text)
    end

    @test occursin("standard.logpdf", string(total_ast))

    locations = [0.1, 0.2, 0.4, 0.5]
    scales = [0.8, 1.0, 1.3, 1.5]
    @test untyped_total(0.25, locations, scale) ≈ sum(
        _authored_plate_normal(0.25, item, scale) for item in locations)

    zipped_reference = [
        _authored_plate_normal(xs[i], locations[i], scales[i])
        for i in eachindex(xs)
    ]
    @test total(xs, locations, scales) ≈ sum(zipped_reference)
    @test pointwise(xs, locations, scales) ≈ zipped_reference
    @test _authored_plate_allocated(total, xs, locations, scales) == 0
    @test total(xs, locations, scale) ≈
        sum(_authored_plate_normal(xs[i], locations[i], scale)
            for i in eachindex(xs))

    both_have = prepare(authored_normal_both_loglik)
    @test both_have(xs, location, scale, log(scale)) ≈ sum(reference)
    both_have_scalar = plate_body(first(plan(authored_normal_both_loglik).recipes))
    # An unproven typed endpoint needs a private checked invocation boundary.
    # Its forwarding identities do not change the authored recipes. The
    # endpoint's typed local `z::Float64` is declared under its endpoint-scoped
    # name; `standardized` carries no proof of `Float64` before the call
    # check, so that declaration keeps its own single-input recipe.
    public_recipes = filter(both_have_scalar.recipes) do recipe
        !ReactiveKernels._generated_value_name(only(recipe.outputs).name)
    end
    @test [only(recipe.outputs).name for recipe in public_recipes] ==
          [:standardized, :logpdf__z, Symbol("standard.logpdf"), :logpdf]
    typed_local = public_recipes[2]
    @test [value.name for value in typed_local.inputs] == [:standardized]
    @test only(typed_local.outputs).declaration.type === Float64
    @test only(typed_local.outputs).declaration.role === :local
    @test all(recipe -> recipe.op === identity,
              setdiff(both_have_scalar.recipes, public_recipes))
    @test any(check -> check.f isa ReactiveKernels._AuthoredCallCheck,
              both_have_scalar.checks)
    @test !occursin("KernelObjectSpec", string(code_expr(both_have)))

    θ = [0.25 * index for index in 1:8]
    μ = 1.5
    τ = 2.0
    log_τ = log(τ)
    eight_schools_prior = prepare(authored_eight_schools_prior)
    expected_prior =
        _authored_plate_normal(μ, 0.0, 5.0) +
        _authored_plate_cauchy(τ, 0.0, τ) +
        sum(_authored_plate_normal(value, μ, τ) for value in θ)
    @test eight_schools_prior(θ, μ, τ, log_τ) ≈ expected_prior
    eight_schools_plan = plan(authored_eight_schools_prior)
    @test any(recipe -> recipe.source == 0.0, eight_schools_plan.recipes)
    @test any(recipe -> recipe.source == 5.0, eight_schools_plan.recipes)
    @test all(!(recipe.op isa PreparedKernel) for recipe in eight_schools_plan.recipes)
    @test !occursin("KernelObjectSpec", string(code_expr(eight_schools_prior)))

    # Julia broadcast semantics include singleton expansion.
    @test pointwise(xs, locations[1:1], scale) ≈
        [_authored_plate_normal(x, only(locations[1:1]), scale) for x in xs]

    location_grid = reshape(locations[1:3], 1, :)
    scale_grid = reshape(scales[1:2], 1, 1, :)
    grid_reference = _authored_plate_normal.(xs, location_grid, scale_grid)
    @test pointwise(xs, location_grid, scale_grid) ≈ grid_reference
    @test total(xs, location_grid, scale_grid) ≈ sum(grid_reference)

    @test_throws DimensionMismatch total(xs, locations[1:3], scales)
    @test_throws DimensionMismatch total(xs, [locations; 0.6], scales)
end

@testset "authored plate block: computed endpoint method argument" begin
    w = [0.5, 1.5, 2.0, 3.0]
    location = 0.1
    scale = 1.3

    # A computed method argument `log(wi)` produces the SAME graph, and the same
    # numbers, as precomputing the transformed response in a transformed-data
    # node (`workaround_loglik`) and passing the bare port.
    transformed = prepare(authored_transformed_response_loglik)
    precomputed = prepare(untyped_authored_normal_loglik)
    reference = sum(_authored_plate_normal(log(wi), location, scale) for wi in w)

    @test transformed(w, location, scale) ≈ reference
    @test transformed(w, location, scale) ≈ precomputed(log.(w), location, scale)
    @test _authored_plate_allocated(
        transformed, w, location, scale) == 0

    # A bare name that is not a declared caller port is still rejected — the
    # method argument path only gained expression materialization, not the
    # ability to reference an undeclared local.
    @test_throws ArgumentError @macroexpand @kernel _authored_undeclared_arg(
            w::Vector{Float64}, location, scale) = begin
        pointwise = plate(w, location, scale) do wi, li, si
            authored_normal(li, si).logpdf(missing_port)
        end
        return sum(pointwise)
    end
end

@testset "authored plate block: graph-derived broadcast scheduling" begin
    observations = collect(range(-1.0, 1.0; length = 7))
    locations = reshape([-0.4, 0.2, 0.7], 1, :)
    scales = reshape([0.8, 1.1, 1.7, 2.2], 1, 1, :)
    reference = _authored_plate_normal.(observations, locations, scales)

    total = prepare(authored_axis_loglik)
    pointwise = prepare(extract(authored_axis_loglik; want = :pointwise))
    both = prepare(extract(
        authored_axis_loglik; want = (:pointwise, :__return__)))

    scalar_plan = plate_body(first(plan(authored_axis_loglik).recipes))
    scalar_names = [only(recipe.outputs).name for recipe in scalar_plan.recipes]
    @test :log_scale in scalar_names
    @test all(!(recipe.op isa PreparedKernel) for recipe in scalar_plan.recipes)

    # Julia's instantiated broadcast dimensions are the logical axes. The
    # transparent dependency graph proves that `log(scale)` depends only on
    # the third one, so it runs once per scale coordinate, not once per cell.
    for (kernel, expected) in (
            (total, sum(reference)),
            (pointwise, reference))
        _AUTHORED_PLATE_SCALE_CALLS[] = 0
        @test kernel(observations, locations, scales) ≈ expected
        @test _AUTHORED_PLATE_SCALE_CALLS[] == length(scales)
    end
    _AUTHORED_PLATE_SCALE_CALLS[] = 0
    both_result = both(observations, locations, scales)
    @test first(both_result) ≈ reference
    @test last(both_result) ≈ sum(reference)
    @test _AUTHORED_PLATE_SCALE_CALLS[] == length(scales)

    generated = string(code_expr(total))
    @test occursin("_plate_dependency_changed", generated)
    @test _authored_plate_one_loop_per_variant(code_expr(total))
    @test !occursin("similar", generated)

    total(observations, locations, scales)
    _AUTHORED_PLATE_SCALE_CALLS[] = 0
    @test _authored_plate_steady_allocated(
        total, observations, locations, scales) == 0
    @test _AUTHORED_PLATE_SCALE_CALLS[] == length(scales)

    # Broadcast compatibility is established before any pure recipe executes.
    _AUTHORED_PLATE_SCALE_CALLS[] = 0
    @test_throws DimensionMismatch total(
        observations, vec(locations), scales)
    @test _AUTHORED_PLATE_SCALE_CALLS[] == 0

    # A plate is a pure map/reduction contract. Ordinary opaque leaf callables
    # are pure by default; a recipe explicitly known to be effectful is not a
    # plate execution mode and cannot be selected into the scalar plan.
    @test_throws PlanningError (@kernel begin
        scale
        pointwise = plate(scale) do si
            @recipe (effectful = true) y = si + 1
            return y
        end
        return sum(pointwise)
    end)
end

@testset "authored plate block: second transparent object endpoint" begin
    xs = [-0.8, 0.2, 1.1]
    location = -0.1
    scale = 0.9
    reference = [_authored_plate_cauchy(x, location, scale) for x in xs]
    @test authored_cauchy_loglik(xs, location, scale) ≈ sum(reference)
    @test prepare(extract(authored_cauchy_loglik; want = :pointwise))(
        xs, location, scale) ≈ reference
end


@testset "authored plate block: Ref marks an array-valued atom" begin
    observations = [[1.0, -0.5], [0.3, 0.8], [-0.4, 1.2]]
    location = [0.2, -0.1]
    reference = [-0.5 * sum(abs2, x .- location) for x in observations]

    pointwise = prepare(extract(authored_vector_loglik; want = :pointwise))
    total = prepare(authored_vector_loglik)
    untyped_total = prepare(untyped_authored_vector_loglik)
    @test pointwise(observations, location) ≈ reference
    @test total(observations, location) ≈ sum(reference)
    @test untyped_total(observations, location) ≈ sum(reference)
    @test untyped_total.f isa ReactiveKernels._ArrayFunction
    @test _authored_plate_one_loop_per_variant(code_expr(total))
    @test !occursin("similar", string(code_expr(total)))
end

@testset "authored plate block: derived iterable arguments" begin
    matrix = [1.0 2.0 3.0; 4.0 5.0 6.0]
    column_offsets = [0.25, 0.5, 0.75]
    column_reference = [
        sum(column) + column_offsets[index]
        for (index, column) in enumerate(eachcol(matrix))
    ]

    column_total = prepare(authored_eachcol_sum)
    column_pointwise = prepare(extract(authored_eachcol_sum; want = :pointwise))
    @test column_total(matrix, column_offsets) == sum(column_reference)
    @test column_pointwise(matrix, column_offsets) == column_reference
    @test count(recipe -> recipe.source == :(eachcol(matrix)),
                authored_eachcol_sum.graph.recipes) == 1
    @test length(plan(authored_eachcol_sum).recipes) == 3
    @test _authored_plate_one_loop_per_variant(code_expr(column_total))
    @test !occursin("similar", string(code_expr(column_total)))

    row_offsets = [0.5, 1.5]
    row_reference = [
        sum(row) + row_offsets[index] + 1.0
        for (index, row) in enumerate(eachrow(matrix))
    ]
    row_total = prepare(authored_eachrow_derived_sum)
    row_pointwise = prepare(extract(authored_eachrow_derived_sum; want = :pointwise))
    @test row_total(matrix, row_offsets) == sum(row_reference)
    @test row_pointwise(matrix, row_offsets) == row_reference
    @test count(recipe -> recipe.source == :(eachrow(matrix)),
                authored_eachrow_derived_sum.graph.recipes) == 1
    @test count(recipe -> recipe.source == :(offsets .+ 1.0),
                authored_eachrow_derived_sum.graph.recipes) == 1
    @test _authored_plate_one_loop_per_variant(code_expr(row_total))

    values = [-1.0, 0.5, 2.0]
    atomic_offsets = [0.25, 0.75]
    atomic_reference = [
        value + sum(atomic_offsets .+ 1.0) for value in values
    ]
    atomic_total = prepare(authored_ref_derived_sum)
    atomic_pointwise = prepare(extract(authored_ref_derived_sum; want = :pointwise))
    @test atomic_total(values, atomic_offsets) == sum(atomic_reference)
    @test atomic_pointwise(values, atomic_offsets) == atomic_reference
    @test count(recipe -> recipe.source == :(offsets .+ 1.0),
                authored_ref_derived_sum.graph.recipes) == 1
    @test _authored_plate_one_loop_per_variant(code_expr(atomic_total))
    @test !occursin("similar", string(code_expr(atomic_total)))

    logits = [1.0 -0.5 0.25; 0.0 1.25 -0.75; -1.0 0.5 1.5]
    observed = [1, 2, 3]
    categorical_reference = [
        column[observed[index]] - _authored_logsumexp(column)
        for (index, column) in enumerate(eachcol(logits))
    ]
    categorical_total = prepare(authored_eachcol_categorical)
    categorical_pointwise = prepare(extract(
        authored_eachcol_categorical; want = :pointwise))
    @test categorical_total(logits, observed) ≈ sum(categorical_reference)
    @test categorical_pointwise(logits, observed) ≈ categorical_reference
    @test count(recipe -> recipe.source == :(eachcol(logits)),
                authored_eachcol_categorical.graph.recipes) == 1
    @test _authored_plate_one_loop_per_variant(code_expr(categorical_total))
    @test !occursin("similar", string(code_expr(categorical_total)))

    W = [0.25 -0.5; 0.75 1.0]
    b = [-0.25, 0.5]
    coefficients = vcat(vec(W), b)
    normal_reference = sum(
        _authored_plate_normal(value, 0.0, 1.0) for value in coefficients)
    normal_total = prepare(authored_vcat_normal)
    @test normal_total(W, b) ≈ normal_reference
    @test count(recipe -> recipe.source == :(vcat(vec(W), b)),
                authored_vcat_normal.graph.recipes) == 1
    @test _authored_plate_one_loop_per_variant(code_expr(normal_total))
    @test !occursin("similar", string(code_expr(normal_total)))
end

# A nested object-endpoint call after a cell-local in a plate cell. The inline
# form was the only working spelling; a typed cell-local collapsed the cell
# return type to Any (`:__return__` vs the endpoint output type), and a keyword
# owner binding could not reference a cell-local. All three now author, agree
# numerically, and stay buffer-free; the log-link keyword route additionally
# drops the object's internal log(scale) round trip.
@kernel authored_plate_endpoint_inline(x, location, scale) = begin
    pointwise = plate(x, location, scale) do xi, li, si
        authored_normal(li, exp(si)).logpdf(xi)
    end
    return sum(pointwise)
end

@kernel authored_plate_endpoint_typed_local(x, location, scale) = begin
    pointwise = plate(x, location, scale) do xi, li, si
        log_scale::Float64 = si
        authored_normal(li, exp(log_scale)).logpdf(xi)
    end
    return sum(pointwise)
end

@kernel authored_plate_endpoint_keyword_typed(x, location, scale) = begin
    pointwise = plate(x, location, scale) do xi, li, si
        log_scale::Float64 = si
        authored_normal(;
            location = li, scale = exp(log_scale), log_scale = log_scale).logpdf(xi)
    end
    return sum(pointwise)
end

@kernel authored_plate_endpoint_keyword_untyped(x, location, scale) = begin
    pointwise = plate(x, location, scale) do xi, li, si
        log_scale = si
        authored_normal(;
            location = li, scale = exp(log_scale), log_scale = log_scale).logpdf(xi)
    end
    return sum(pointwise)
end

# A poisson-like log-link object whose only `log` is the rate round trip (no
# `log(2π)` normalizer to confound the round-trip check below). The `rate`
# HAVE-route lets a caller supply either `rate` or `log_rate`.
@kernel authored_rate_kernel(rate::Float64) = begin
    log_rate::Float64 = log(rate)
    @recipe rate::Float64 = exp(log_rate)
    logpdf(k::Float64)::Float64 = k * log_rate - rate
end

@kernel authored_rate_forced(k, lograte) = begin
    pointwise = plate(k, lograte) do ki, lri
        lr = lri
        authored_rate_kernel(exp(lr)).logpdf(ki)
    end
    return sum(pointwise)
end

@kernel authored_rate_direct(k, lograte) = begin
    pointwise = plate(k, lograte) do ki, lri
        lr = lri
        authored_rate_kernel(; log_rate = lr, rate = exp(lr)).logpdf(ki)
    end
    return sum(pointwise)
end

_authored_plate_log_recipe_count(cell) =
    count(recipe -> occursin("log(", string(recipe.source)), cell.recipes)

@testset "authored plate block: cell-local before a nested endpoint call" begin
    x = [0.1, 0.2, -0.3]
    location = [0.0, 0.5, -0.5]
    scale = [0.0, 0.1, -0.1]
    reference = sum(
        _authored_plate_normal(x[i], location[i], exp(scale[i])) for i in eachindex(x))

    for spec in (authored_plate_endpoint_inline,
                 authored_plate_endpoint_typed_local,
                 authored_plate_endpoint_keyword_typed,
                 authored_plate_endpoint_keyword_untyped)
        total = prepare(spec)
        @test total(x, location, scale) ≈ reference
        @test _authored_plate_one_loop_per_variant(code_expr(total))
        @test !occursin("similar", string(code_expr(total)))
    end

    # The keyword log-link route supplies `log_rate` from a cell-local directly,
    # so the cell plan carries no `log(rate)` round trip; the forced `rate = exp`
    # route (also authored via a cell-local here) must still recompute it.
    k = [3.0, 5.0, 2.0]
    lograte = [-0.5, 0.25, 1.0]
    @test authored_rate_direct(k, lograte) ≈ authored_rate_forced(k, lograte)
    forced_cell = plate_body(first(plan(authored_rate_forced).recipes))
    direct_cell = plate_body(first(plan(authored_rate_direct).recipes))
    @test _authored_plate_log_recipe_count(forced_cell) == 1
    @test _authored_plate_log_recipe_count(direct_cell) == 0
    @test !occursin("similar", string(code_expr(prepare(authored_rate_direct))))

    # A genuine undeclared owner port must still fail loudly, not be swept in as a
    # cell-local materialization.
    @test_throws ArgumentError @macroexpand @kernel authored_plate_endpoint_bad(
            x, location, scale) = begin
        pointwise = plate(x, location, scale) do xi, li, si
            authored_normal(;
                location = li, scale = exp(si), log_scale = missing_port).logpdf(xi)
        end
        return sum(pointwise)
    end
end

@testset "authored plate marker: untyped scalar leading arg (want=:pointwise)" begin
    # Regression guard (source-review catch by ReactiveKernels:performance): the
    # static axis-marker fast path must NOT select an untyped (metadata-`Any`)
    # leading argument that holds a runtime SCALAR. `want=:pointwise` materializes
    # `_plate_similar_output(marker, ...)`, so a wrong marker builds the pointwise buffer from a
    # scalar (or errors). Here `plate(x, location, scale)` is called with a scalar
    # `x` and a vector `location`; `_authored_plate_is_axis` skips `x` and selects
    # `location`, so the static classifier — for which an `Any` port is
    # `:ambiguous` — must fall back to the runtime marker and reach the same axis.
    # This is the correctness companion to the `test_ad.jl` Enzyme regression: the
    # M0-shaped case proves the fast path lowers, this proves it never fires when
    # it cannot prove the axis.
    pointwise = prepare(extract(untyped_authored_normal_loglik; want = :pointwise))
    x = 0.25
    location = [0.1, 0.2, 0.4, 0.5]
    scale = 0.8
    result = pointwise(x, location, scale)
    reference = [-0.5 * log(2π) - 0.5 * ((x - location[i]) / scale)^2 - log(scale)
                 for i in eachindex(location)]
    @test result isa AbstractVector
    @test length(result) == length(location)
    @test result ≈ reference
end

module TupleAxisNative
using ReactiveKernels

@kernel broadcast_axes(q::Vector{Float64}, x, y) = begin
    pointwise = plate(x, y) do xi, yi
        xi + sum(q) * yi
    end
    total::Float64 = sum(pointwise)
    return total
end

# A plate whose ONLY batched axis is a tuple (no array co-operand).
@kernel tuple_only(q::Vector{Float64}, x) = begin
    pointwise = plate(x) do xi
        xi + sum(q)
    end
    total::Float64 = sum(pointwise)
    return total
end
end

@testset "authored plate native: tuple / singleton axis pointwise output" begin
    # Regression (todo `native-tuple-axi`, reporter ReactiveKernels:performance):
    # a `Tuple` is admitted as a batched axis — `_static_plate_axis_class(
    # ::Type{<:Tuple}) === :axis` and `_authored_plate_is_axis(::Tuple)` accept it —
    # so the static marker binds to a tuple argument. The pointwise buffer was then
    # allocated with a bare `similar(marker, T, axes)`, which has NO method for a
    # `Tuple` marker: the native `k(q)` crashed with
    # `similar(::Tuple{Float64}, ::Type{Float64}, ::Tuple{Base.OneTo{Int}})`.
    # `_plate_similar_output` allocates a plain `Array` for a tuple marker, matching
    # Julia's broadcast container rule (`x .+ sum(q) .* y` is a `Vector`).
    q = [0.7, -0.3]

    # A tuple axis beside a Vector axis, both `want`s.
    for (x, y) in (((1.0,), collect(1.0:32)),        # singleton tuple, real broadcast
                   ((1.0, 2.0, 3.0), fill(0.5, 3)))  # multi-element tuple
        k = prepare(TupleAxisNative.broadcast_axes; want = :pointwise, bound = (; x, y))
        result = k(q)
        reference = x .+ sum(q) .* y
        @test result isa Vector{Float64}
        @test size(result) == size(reference)
        @test result ≈ reference
        # The total path (no pointwise buffer) already worked; keep it in parity.
        ktot = prepare(TupleAxisNative.broadcast_axes; want = :total, bound = (; x, y))
        @test ktot(q) ≈ sum(reference)
    end

    # A plate whose SOLE axis is a tuple. `_plate_similar`'s style-combine cannot
    # cover this — a lone `Style{Tuple}` materializes a tuple, not an array — so it
    # exercises the `_plate_similar_output(::Tuple, …)` marker dispatch directly.
    x = (1.0, 2.0, 3.0, 4.0)
    k = prepare(TupleAxisNative.tuple_only; want = :pointwise, bound = (; x))
    result = k(q)
    reference = collect(x) .+ sum(q)
    @test result isa Vector{Float64}
    @test result ≈ reference
end

module UninferredPlateCells
using ReactiveKernels

# Hides the cell's result type from inference, as Julia's inference can for a
# nested prepared kernel called in a lazy arm (`_declare_typed_output!`).
opaque(x) = Base.inferencebarrier(x)

@kernel group_total(groups) = begin
    cells = plate(groups) do xs
        opaque(2.0 * sum(xs))
    end
    total = sum(cells)
    return total
end

@kernel indexed_total(idx, values) = begin
    cells = plate(idx) do i
        opaque(values[i])
    end
    total = sum(cells)
    return total
end

@kernel scan_total(xs) = begin
    trajectory = scan(xs; init = 0.0) do carry, x
        next = carry + x
        (next, next)
    end
    cells = plate(trajectory) do t
        opaque(2.0 * t)
    end
    total = sum(cells)
    return total
end
end

@testset "authored plate total: cells whose result type does not infer" begin
    # Regression (todo `1a2te8d`): the fused total of a cell inferred as `Any`
    # was seeded with `zero(eltype(axis))`, which fails for an axis of vectors
    # with `zero(::Type{Vector{Float64}})`. The first cell now starts the total.
    U = UninferredPlateCells
    groups = prepare(U.group_total)
    @test groups([[1.0, 2.0], [0.5], Float64[]]) === 7.0
    # refused: like Base's `sum(Any[])`, an empty sum of cells without an
    # inferred element type has no zero; the error names the declaration.
    @test_throws "Declare the cell's result type" groups(Vector{Float64}[])

    # An empty numeric axis keeps its element type's zero.
    indexed = prepare(U.indexed_total)
    @test indexed([1, 3], [0.5, 1.0, 2.0]) === 2.5
    @test indexed(Int[], [0.5]) === 0

    # The same seed when a summed plate consumes a scan in its loop.
    scanned = prepare(U.scan_total)
    @test !occursin("trajectory", string(code_expr(scanned)))
    @test scanned([1.0, 2.0]) === 8.0
    @test scanned(Float64[]) === 0.0
end

module ArrayPlateCells
using ReactiveKernels

@kernel scaled_total(groups, b) = begin
    cells = plate(groups) do xs
        b .* xs
    end
    total = sum(cells)
    return total
end

@kernel pair_total(x1, x2, b) = begin
    cells = plate(x1, x2) do u, v
        [b * u, b * v]
    end
    total = sum(cells)
    return total
end

@kernel outer_total(groups) = begin
    cells = plate(groups) do xs
        xs * xs'
    end
    total = sum(cells)
    return total
end

@kernel scan_pair_total(xs) = begin
    trajectory = scan(xs; init = 0.0) do carry, x
        next = carry + x
        (next, next)
    end
    cells = plate(trajectory) do t
        [t, 2.0 * t]
    end
    total = sum(cells)
    return total
end
end

@testset "authored plate total: cells that hold arrays" begin
    # Regression (snag `summing-a-plate-eba2648d`): the fused total of cells
    # inferred as a concrete array type was seeded with `zero(T)`, which
    # `Vector{Float64}` lacks. As Julia's `sum`, the first cell starts it.
    P = ArrayPlateCells
    groups = [[1.0, 2.0], [3.0, -1.0], [0.5, 0.25]]
    scaled = prepare(P.scaled_total)
    @test occursin("_plate_total_seed", string(code_expr(scaled)))
    @test scaled(groups, 0.3) ≈ sum([0.3 .* xs for xs in groups])
    @test scaled([[1.0, 2.0]], 2.0) == [2.0, 4.0]
    @test groups == [[1.0, 2.0], [3.0, -1.0], [0.5, 0.25]]
    # refused: as Julia's `sum`, cells of different lengths do not add.
    @test_throws DimensionMismatch scaled([[1.0, 2.0], [3.0]], 1.0)
    # refused: as `sum(Vector{Float64}[])`, a sum of no arrays has no zero.
    @test_throws MethodError sum(Vector{Float64}[])
    # Julia 1.14 writes the type of a type in a message as `Core.TypeEgal{T}`.
    no_zero = "zero(::$(Core.Typeof(Vector{Float64})))"
    @test_throws no_zero scaled(Vector{Float64}[], 1.0)

    pairs = prepare(P.pair_total)
    @test pairs([1.0, 3.0, 0.5], [2.0, -1.0, 0.25], 0.3) ≈ [0.3 * 4.5, 0.3 * 1.25]

    outer = prepare(P.outer_total)
    @test outer(groups) ≈ sum(xs * xs' for xs in groups)

    # The same first-cell total when a summed plate consumes a scan.
    scanned = prepare(P.scan_pair_total)
    @test !occursin("trajectory", string(code_expr(scanned)))
    @test scanned([1.0, 2.0, 0.5]) ≈ [1.0 + 3.0 + 3.5, 2.0 * (1.0 + 3.0 + 3.5)]
    @test_throws no_zero scanned(Float64[])
end

@testset "authored plate chain: redundant axis-check elision + preserved domain guards" begin
    # snag composed-authore: a fused authored plate chain absorbed one axis-check
    # group per sub-plate, so it emitted redundant pre-loop
    # `_plate_require_axes(combine_axes(...))` calls an equivalent single plate
    # never has (the only codegen difference; reported to slow the primal under
    # concurrent load, but NOT reproducible under controlled conditions —
    # structural cleanup, not a proven speedup). These lock BOTH halves of it:
    # the redundant checks are ELIDED over typed/bound array ports, and
    # each producer keeps its own domain, including Julia's valid zero-axis
    # domain, instead of silently borrowing a sibling's axis.

    # POSITIVE — check elision + value: a typed fused chain lowers to the SAME
    # number of axis checks as the equivalent single plate, and the same value.
    @kernel _ce_chain(q::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
        location::Float64 = q[1]
        slope::Float64 = q[2]
        middle = plate(x, location) do xi, loc
            2.0 * xi + loc
        end
        pointwise = plate(y, middle, slope) do yi, mi, sl
            yi + mi^2 + sl * mi
        end
        total::Float64 = sum(pointwise)
    end
    @kernel _ce_oneplate(q::Vector{Float64}, x::Vector{Float64}, y::Vector{Float64}) = begin
        location::Float64 = q[1]
        slope::Float64 = q[2]
        pointwise = plate(x, y, location, slope) do xi, yi, loc, sl
            mi = 2.0 * xi + loc
            yi + mi^2 + sl * mi
        end
        total::Float64 = sum(pointwise)
    end
    q = [0.3, -0.4]
    x = collect(range(-1.0, 1.0; length = 16))
    y = collect(range(0.25, -0.25; length = 16))
    ch = prepare(_ce_chain; have = (:q, :x, :y), want = :total, bound = (; x, y))
    op = prepare(_ce_oneplate; have = (:q, :x, :y), want = :total, bound = (; x, y))
    @test ch(q) ≈ op(q)
    axis_checks(k) = count("_plate_require_axes", string(code_expr(k)))
    @test axis_checks(ch) == axis_checks(op)   # redundant per-sub-plate checks elided
    @test axis_checks(ch) == 1

    # A scalar or Ref producer evaluates its one zero-axis cell, then the next
    # plate broadcasts that returned value over its own vector domain.
    @kernel _ce_scalar_producer(s::Float64, y::Vector{Float64}) = begin
        producer = plate(s) do si
            si * 2.0
        end
        pointwise = plate(y, producer) do yi, pj
            yi + pj
        end
        total::Float64 = sum(pointwise)
    end
    ksp = prepare(_ce_scalar_producer)
    @test ksp(2.0, y) ≈ sum(y .+ ((si -> si * 2.0).(2.0)))

    @kernel _ce_ref_producer(a::Float64, y::Vector{Float64}) = begin
        producer = plate(Ref(a)) do ra
            ra * 2.0
        end
        pointwise = plate(y, producer) do yi, pj
            yi + pj
        end
        total::Float64 = sum(pointwise)
    end
    krp = prepare(_ce_ref_producer)
    @test krp(2.0, y) ≈ sum(y .+ ((ra -> ra * 2.0).(Ref(2.0))))
end

@testset "authored plate block: automatic caller-scalar threading" begin
    @kernel _free_scalar_plate(
            y::Vector{Float64}, mu::Vector{Float64}, s::Float64) = begin
        pointwise = plate(y, mu) do yi, mui
            (mui + s)^2 + yi
        end
        total::Float64 = sum(pointwise)
    end

    y = [0.2, -0.4, 1.1]
    mu = [0.0, 0.3, -0.2]
    kernel = prepare(_free_scalar_plate; want = :total)
    @test kernel(y, mu, 0.7) ≈ sum(((m + 0.7)^2 + obs)
                                   for (obs, m) in zip(y, mu))
end

# A module global that a kernel-local below shadows: the cell must read the
# kernel-local, as a Julia closure would, never this binding.
const _captured_shadowed = [100.0, 200.0, 300.0]

@testset "authored plate block: a captured enclosing name is the whole value" begin
    # A cell reads an enclosing name as a Julia closure does. Only the plate's
    # explicit non-`Ref` arguments are zipped; a capture enters whole, like an
    # explicit `Ref(name)` (snag rk-plate-body-ca-091ef037).
    @kernel _captured_vector_plate(x, d) = begin
        cells = plate(eachindex(d), d) do s, dd
            x[s] + dd
        end
        return cells
    end
    @kernel _reffed_vector_plate(x, d) = begin
        cells = plate(eachindex(d), Ref(x), d) do s, xs, dd
            xs[s] + dd
        end
        return cells
    end
    @kernel _captured_whole_plate(x, d) = begin
        cells = plate(d) do dd
            x[1] + length(x) + dd
        end
        return cells
    end
    @kernel _captured_derived_plate(x, d) = begin
        _captured_shadowed = x .+ 1.0
        cells = plate(eachindex(d), d) do s, dd
            _captured_shadowed[s] + dd
        end
        return cells
    end
    @kernel _captured_container_plate(t, p, d) = begin
        cells = plate(d) do dd
            t[2] + p.a + dd
        end
        return cells
    end
    @kernel _captured_nested_plate(groups, w) = begin
        group_totals = plate(groups) do observations
            scaled = observations .* 2.0
            inner = plate(eachindex(observations)) do i
                scaled[i] + w[i]
            end
            sum(inner)
        end
        return group_totals
    end

    x, d = [1.0, 2.0, 3.0], [10.0, 20.0, 30.0]
    captured = prepare(_captured_vector_plate)
    @test captured(x, d) == map((s, dd) -> x[s] + dd, eachindex(d), d)
    @test captured(x, d) == prepare(_reffed_vector_plate)(x, d)
    plate_ops = [r.op for r in plan(_captured_vector_plate).recipes
                 if r.op isa ReactiveKernels._AuthoredPlateOp]
    @test length(plate_ops) == 1
    # Arguments: the materialized `eachindex(d)`, `d`, then the capture `x`.
    @test typeof(only(plate_ops)).parameters[2] == (3,)

    whole = prepare(_captured_whole_plate)
    @test whole(x, d) == map(dd -> x[1] + length(x) + dd, d)
    # A capture shorter than the plate axis is not broadcast against it.
    y = [1.0, 2.0]
    @test whole(y, d) == map(dd -> y[1] + length(y) + dd, d)

    # A kernel-local the cell reads is captured too; a same-named module
    # global does not leak in.
    @test prepare(_captured_derived_plate)(x, d) ==
          map((s, dd) -> x[s] + 1.0 + dd, eachindex(d), d)
    @test prepare(_captured_container_plate)((1.0, 2.0, 3.0), (; a = 5.0), d) ==
          d .+ 7.0

    # An inner cell captures an outer cell's local and a kernel port.
    groups = [[1.0, 2.0], [4.0]]
    w = [0.5, 0.25]
    @test prepare(_captured_nested_plate)(groups, w) ==
          [sum(2.0 .* g .+ w[eachindex(g)]) for g in groups]
end

@testset "authored plate block: keyword-call authoring without semicolon" begin
    scale_logpdf(; logit) = -log1pexp(-logit)
    @kernel _kw_call_plate(e::Vector{Float64}) = begin
        pointwise = plate(e) do ei
            scale_logpdf(logit = ei) * ei
        end
        total::Float64 = sum(pointwise)
    end

    e = [-1.0, 0.0, 0.25, 2.0]
    expected = map(e) do x
        -log1pexp(-x) * x
    end
    @test prepare(_kw_call_plate; want = :pointwise)(e) ≈ expected
end

# A plate cell whose fused closure carries a LOOP — a `sum(generator)` over an
# inner host axis, the dose-superposition shape — was a real function call on
# every plate coordinate on Julia 1.10: the inlining heuristic refuses a
# loop-carrying closure, so the cell's loop invariants (`plan.shifts`,
# `eachindex`) were recomputed per observation, at 2× the time of the same
# body written inline. `_kernel_source_call` now callsite-inlines the native
# fused closure (snag `generator-plate-e160f4c2`). Julia 1.12 inlines this
# closure on its own, so the plain-call control is asserted only where the
# heuristic refuses it.
@testset "authored plate cell: a loop-carrying cell closure is inlined into the native loop" begin
    plan = (; shifts = [0, 4, 9], nobs = 4096)
    _slots(plan) = eachindex(plan.shifts)
    _lookup(observation, plan, i) = observation - plan.shifts[i]
    @kernel _generator_cell(plan, units, weights) = begin
        observations::UnitRange{Int} = 1:plan.nobs
        concentration::Vector{Float64} = plate(observations) do observation
            sum((ifelse(_lookup(observation, plan, i) > 0,
                        units[max(_lookup(observation, plan, i), 1)] * weights[i],
                        0.0)
                 for i in _slots(plan)); init = 0.0)
        end
        return concentration
    end
    units = [sin(0.01k) + 1.5 for k in 1:plan.nobs]
    weights = [0.5, 1.25, 0.75]
    kernel = prepare(_generator_cell)
    reference = [sum(observation - s > 0 ? units[observation - s] * w : 0.0
                     for (s, w) in zip(plan.shifts, weights))
                 for observation in 1:plan.nobs]
    @test kernel(plan, units, weights) ≈ reference
    # Output-only allocation: a per-cell allocation would add ≥ 32 B per observation.
    kernel(plan, units, weights)
    @test (@allocated kernel(plan, units, weights)) < 3 * sizeof(Float64) * plan.nobs

    # The cell op is the fused closure whose recipe yields the plate value; its
    # closure arguments are the do-block formals in recipe-input order.
    cell_index = only(i for (i, recipe) in enumerate(kernel.lowered_recipes)
                      if [v.name for v in recipe.outputs] == [:__plate_value__])
    # The table holds the cell's source record; a loop-carrying cell is a
    # source Julia owns, so the record calls its native closure.
    op = kernel.callables[cell_index]
    @test op isa ReactiveKernels._KernelSource
    @test op.native !== nothing
    formal_types = Dict(:plan => typeof(plan), :observation => Int,
                        :units => typeof(units), :weights => typeof(weights))
    argtypes = Tuple(formal_types[v.name] for v in kernel.lowered_recipes[cell_index].inputs)
    invokes_closure(f, types) = any(only(Base.code_typed(f, types; optimize = true))[1].code) do stmt
        stmt isa Expr && stmt.head === :invoke || return false
        callee = stmt.args[1]
        callee isa Core.CodeInstance && (callee = callee.def)
        callee isa Core.MethodInstance || return false
        # The specialized signature names the concrete closure type (a cell
        # closure over local helpers is parametric; the method's own `sig` is not).
        callee.specTypes isa DataType && callee.specTypes.parameters[1] === typeof(op.native)
    end
    @test !invokes_closure(op, argtypes)
    # Negative control: explicitly keep the same source callable as an invoke,
    # independently of the Julia version's ordinary inlining heuristic.
    # Fixed arity on purpose: a forwarded `args...` splat is left unspecialized
    # and lowers to a dynamic apply, which the `invoke` scan cannot see.
    retained_call(op, a, b, c, d) = Base.@noinline op.native(a, b, c, d)
    @test length(argtypes) == 4
    @test invokes_closure(retained_call, (typeof(op), argtypes...))
end

# --- RK's own plate reads and stores carry no bounds checks (snag native-lowering-948c4ab6)
# The native plate loop reads each cell argument at a coordinate of
# `CartesianIndices(combine_axes(arguments))` and stores the cell value at the
# same coordinate of a buffer with those axes: both are in bounds by
# construction, as in Base's broadcast `copyto!`. Checked, they kept LLVM from
# vectorizing even an arithmetic cell; a fixed-degree polynomial cell with tuple
# coefficients ran 2.6x its hand loop. The cell body keeps its own checks.
import InteractiveUtils
@kernel _unchecked_affine_plate(xs::Vector{Float64}) = begin
    ys::Vector{Float64} = plate(xs) do x
        muladd(x, 2.0, 1.0)
    end
    return ys
end
@kernel _unchecked_poly_plate(xs::Vector{Float64}, c) = begin
    ys::Vector{Float64} = plate(xs) do x
        evalpoly(x, c)
    end
    return ys
end
@kernel _unchecked_broadcast_plate(a::Matrix{Float64}, b::Matrix{Float64}) = begin
    ys = plate(a, b) do x, y
        x - 2y
    end
    return ys
end
@kernel _checked_cell_plate(xs::Vector{Float64}, idx::Vector{Int}, table::Vector{Float64}) = begin
    ys::Vector{Float64} = plate(xs, idx) do x, i
        x * table[i]
    end
    return ys
end

# A bounds check's throw: `ijl_bounds_error_*` on Julia 1.10, a call to
# `throw_boundserror` from 1.12.
const _BOUNDS_THROW = r"bounds_?error"

# The unchecked-access and vectorization assertions describe code built with
# Julia's default flags. `Pkg.test` in CI runs with `--check-bounds=yes`, which
# disables `@inbounds`, and with line coverage, whose counters keep loops
# scalar. Under those flags the assertions are recorded as skipped; the control
# that a cell's own indexing stays checked holds under every flag.
const _DEFAULT_CODEGEN = Base.JLOptions().check_bounds != 1 &&
                         Base.JLOptions().code_coverage == 0
const _VECTOR_CODEGEN = _DEFAULT_CODEGEN && Sys.ARCH in (:x86_64, :aarch64)

function _plate_entry_llvm(kernel, args...)
    kernel(args...)
    sprint(io -> InteractiveUtils.code_llvm(io,
        ReactiveKernels.RuntimeGeneratedFunctions.generated_callfunc,
        Tuple{typeof(kernel.f.native), typeof(kernel.constants), typeof(kernel.callables),
              map(typeof, args)...};
        debuginfo = :none))
end

@testset "authored plate native: RK's own cell reads and stores are unchecked" begin
    xs = [1 / (k + 0.5) for k in 0:999]
    coefficients = [1.0, -0.25, 0.125, 0.3, -0.07, 0.011]
    affine = prepare(_unchecked_affine_plate)
    poly = prepare(_unchecked_poly_plate)
    @test affine(xs) == muladd.(xs, 2.0, 1.0)
    # `muladd` leaves contraction to the compiler, so compare to rounding.
    @test poly(xs, Tuple(coefficients)) ≈ evalpoly.(xs, Ref(Tuple(coefficients))) rtol = 1e-14
    @test poly(xs, coefficients) ≈ evalpoly.(xs, Ref(coefficients)) rtol = 1e-14
    @test affine(Float64[]) == Float64[]

    # Singleton expansion reads through Base's extruded projection unchanged.
    broadcast_plate = prepare(_unchecked_broadcast_plate)
    a, b = reshape([0.5, 1.5, -2.0], 3, 1), reshape([1.0, 2.0, 3.0, 4.0], 1, 4)
    @test broadcast_plate(a, b) == a .- 2 .* b
    @test broadcast_plate(a, repeat(b, 3)) == a .- 2 .* b

    # Neither the plate's projection nor its store is checked, so the cell loop
    # vectorizes like the hand loop.
    for (kernel, args) in ((affine, (xs,)), (poly, (xs, Tuple(coefficients))))
        llvm = _plate_entry_llvm(kernel, args...)
        if _DEFAULT_CODEGEN
            @test !occursin(_BOUNDS_THROW, llvm)
        else
            @test_skip !occursin(_BOUNDS_THROW, llvm)
        end
        if _VECTOR_CODEGEN
            @test occursin(r"<\d+ x double>", llvm)
        elseif Sys.ARCH in (:x86_64, :aarch64)
            @test_skip occursin(r"<\d+ x double>", llvm)
        end
    end

    # Control: the cell body's own indexing keeps its bounds check.
    checked = prepare(_checked_cell_plate)
    table = [2.0, 3.0, 5.0]
    @test checked([1.0, 2.0, 3.0], [3, 1, 2], table) == [5.0, 4.0, 9.0]
    @test occursin(_BOUNDS_THROW, _plate_entry_llvm(checked, [1.0], [1], table))
    @test_throws BoundsError checked([1.0, 2.0], [1, 4], table)
end

# --- a source-function cell asks for its method without a per-cell loop
# (snags native-lowering-948c4ab6, guarded-kernelso-e7baca4c)
@kernel _two_statement_plate(xs::Vector{Float64}, c::Float64) = begin
    ys::Vector{Float64} = plate(xs) do x
        u = x * c
        u * u + x
    end
    return ys
end
@kernel _gathered_residual_plate(a::Vector{Float64}, idx::Vector{Int},
                                 x::Vector{Float64}, y::Vector{Float64}) = begin
    gathered = ReactiveKernels._readonly_gather(a, idx)
    terms = plate(gathered, x, y) do ai, xi, yi
        -0.5 * (yi - ai * xi)^2
    end
    total::Float64 = sum(terms)
    return total
end

@testset "authored plate native: a source-function cell has no per-call method query" begin
    # A cell body runs through RK's source callable, which asks whether its
    # method is visible in the caller's world. On Julia 1.12 and 1.13
    # `hasmethod` kept a loop over the argument types in every cell
    # (`jl_f__svec_ref`), so these loops stayed scalar.
    xs = [1 / (k + 0.5) for k in 0:999]
    two_statement = prepare(_two_statement_plate)
    @test two_statement(xs, 1.5) == [(x * 1.5) * (x * 1.5) + x for x in xs]
    llvm = _plate_entry_llvm(two_statement, xs, 1.5)
    @test !occursin("svec_ref", llvm)
    if _VECTOR_CODEGEN
        @test occursin(r"<\d+ x double>", llvm)
    elseif Sys.ARCH in (:x86_64, :aarch64)
        @test_skip occursin(r"<\d+ x double>", llvm)
    end
    checked = prepare(_checked_cell_plate)
    @test !occursin("svec_ref", _plate_entry_llvm(checked, [1.0], [1], [2.0]))

    idx = [mod1(7k, 5) for k in 1:64]
    x, y, a = sin.(1:64), cos.(1:64), [0.5, -1.0, 2.0, 0.25, 1.5]
    residual = prepare(_gathered_residual_plate; bound = (; idx, x, y))
    @test residual(a) ≈ sum(-0.5 .* (y .- a[idx] .* x) .^ 2) rtol = 1e-14
    llvm = sprint(io -> InteractiveUtils.code_llvm(io, residual, (Vector{Float64},);
                                                  debuginfo = :none))
    @test !occursin("svec_ref", llvm)
    if _VECTOR_CODEGEN
        @test occursin(r"fmul[^\n]*<\d+ x double>", llvm)
    elseif Sys.ARCH in (:x86_64, :aarch64)
        @test_skip occursin(r"fmul[^\n]*<\d+ x double>", llvm)
    end
end

# --- each cell recipe is emitted once (snag prepared-kernel-ae180d1a)
# A plate argument whose declared type does not say it is one-dimensional (an
# untyped port, bound or live) used to emit every cell recipe it reaches twice:
# above the loop for a value that holds no axis, and inside the loop for one
# that does. A scan in such a cell appeared four times. Each recipe is now
# emitted once, inside the loop; a group whose roots hold no axis runs at the
# first coordinate and is reused.
@kernel _emitted_once_untyped(xs, scale::Float64) = begin
    pointwise = plate(xs) do x
        shifted = x * scale + 0.75
        shifted * shifted
    end
    return sum(pointwise)
end
@kernel _emitted_once_typed(xs::Vector{Float64}, scale::Float64) = begin
    pointwise = plate(xs) do x
        shifted = x * scale + 0.75
        shifted * shifted
    end
    return sum(pointwise)
end
const _EMITTED_ONCE_CALLS = Ref(0)
_emitted_once_log(s) = (_EMITTED_ONCE_CALLS[] += 1; log(s))
@kernel _emitted_once_invariant(xs::Vector{Float64}, s) = begin
    pointwise = plate(xs, s) do x, si
        ls = _emitted_once_log(si)
        x * ls
    end
    return sum(pointwise)
end
# Nothing to compute from the bound scalar alone.
@kernel _emitted_once_scaled(xs::Vector{Float64}, s) = begin
    pointwise = plate(xs, s) do x, si
        x * si
    end
    return sum(pointwise)
end
@kernel _emitted_once_scan_cell(groups, scale::Float64) = begin
    pointwise = plate(groups) do g
        path = scan(g; init = 0.0) do carry, y
            next = carry * 0.125 + y * scale
            (next, next)
        end
        sum(path)
    end
    return sum(pointwise)
end
@kernel _emitted_once_scan_alone(g, s::Float64) = begin
    path = scan(g; init = 0.0) do carry, y
        next = carry * 0.125 + y * s
        (next, next)
    end
    return sum(path)
end
_emitted_count(kernel, literal) =
    count(_ -> true, eachmatch(literal, string(code_expr(kernel))))
# Count actual call sites, following callable-table entries passed as a plate
# program's formal arguments. Type-seed references are not calls to `f`.
function _callable_mentions(kernel, f)
    function matches(node, aliases)
        node === f && return true
        node isa Symbol && return node in aliases
        node isa GlobalRef && return getfield(node.mod, node.name) === f
        node isa QuoteNode && return node.value === f
        node isa Expr && node.head === :ref && length(node.args) == 2 || return false
        node.args[1] === :__callables__ || return false
        index = node.args[2]
        index isa Int && 1 <= index <= length(kernel.callables) &&
            kernel.callables[index] === f
    end
    function visits(node, aliases = Set{Symbol}())
        node isa Expr && node.head !== :quote || return 0
        if node.head === :call && first(node.args) isa ReactiveKernels._PlateProgram
            program = first(node.args).ast
            formals = program.args[1].args
            actuals = node.args[2:end]
            bindings = Set{Symbol}(
                formal for (formal, actual) in zip(formals, actuals)
                if matches(actual, aliases))
            return visits(program.args[2], bindings) +
                sum(arg -> visits(arg, aliases), actuals; init = 0)
        end
        own = node.head === :call && matches(first(node.args), aliases) ? 1 : 0
        own + sum(arg -> visits(arg, aliases), node.args; init = 0)
    end
    visits(code_expr(kernel))
end

@testset "authored plate native: each cell recipe is emitted once" begin
    xs = collect(range(-1.0, 2.0; length = 7))
    reference = sum((xs .* 0.5 .+ 0.75) .^ 2)
    typed = prepare(_emitted_once_typed)
    @test _emitted_count(typed, r"0\.75") == 1
    for kernel in (prepare(_emitted_once_untyped),
                   prepare(_emitted_once_untyped; bound = (; xs)),
                   prepare(_emitted_once_untyped; bound = (; xs = 1:4)))
        @test _emitted_count(kernel, r"0\.75") == 1
    end
    untyped = prepare(_emitted_once_untyped)
    @test untyped(xs, 0.5) == typed(xs, 0.5) ≈ reference
    @test untyped(1:4, 0.5) == typed(collect(1.0:4.0), 0.5)
    @test untyped(Tuple(xs), 0.5) == typed(xs, 0.5)
    @test untyped(Float64[], 0.5) == 0.0
    @test prepare(_emitted_once_untyped; bound = (; xs = 1:4))(0.5) ==
          typed(collect(1.0:4.0), 0.5)

    # A group whose only root is a scalar in an untyped port is a plate
    # invariant: it runs once per call. A value that holds no axis reaches it
    # as its broadcast element, as it reaches every other cell recipe.
    invariant = prepare(_emitted_once_invariant)
    @test _callable_mentions(invariant, _emitted_once_log) == 1
    expected = sum(xs .* log(1.7))
    for s in (1.7, fill(1.7), Ref(1.7))
        _EMITTED_ONCE_CALLS[] = 0
        @test invariant(xs, s) ≈ expected
        @test _EMITTED_ONCE_CALLS[] == 1
    end
    # An axis-valued operand runs it at every coordinate.
    scales = collect(range(0.5, 2.0; length = length(xs)))
    _EMITTED_ONCE_CALLS[] = 0
    @test invariant(xs, scales) ≈ sum(xs .* log.(scales))
    @test _EMITTED_ONCE_CALLS[] == length(xs)

    # A scan in such a cell keeps only its own emission.
    groups = [[1.0, 2.0], [3.0], [0.5, 0.25, 4.0]]
    alone = prepare(_emitted_once_scan_alone)
    for kernel in (prepare(_emitted_once_scan_cell),
                   prepare(_emitted_once_scan_cell; bound = (; groups)))
        @test _emitted_count(kernel, r"0\.125") == _emitted_count(alone, r"0\.125")
    end
    @test prepare(_emitted_once_scan_cell)(groups, 0.5) ≈
          sum(alone(g, 0.5) for g in groups)
end

# --- bound plate arguments lower as their class declares (todo 0hc187j,
# follow-up to snag prepared-kernel-ae180d1a)
# A bound plate argument is a constant, so preparation knows its value's class
# even when its port declares no type. A bound `1:n` domain lowers exactly like
# a declared `UnitRange` (no runtime axis guard, no per-coordinate bookkeeping),
# a bound scalar operand like a declared `Float64` (computed once, above the
# loop). The compiled residual is kept per class: another element type or
# extent of the same class reuses it, another class lowers its own.
@kernel _bound_class_matrix(x, scale) = begin
    pointwise = plate(x, scale) do xi, si
        log_scale = log(si) + 0.0625
        xi * log_scale
    end
    return sum(pointwise)
end
@kernel _declared_class_matrix(x, scale::Matrix{Float64}) = begin
    pointwise = plate(x, scale) do xi, si
        log_scale = log(si) + 0.0625
        xi * log_scale
    end
    return sum(pointwise)
end
function _generated_code_text(kernel)
    parts = String[string(code_expr(kernel))]
    for recipe in kernel.lowered_recipes
        op = recipe.op
        (op isa ReactiveKernels._AuthoredPlateOp ||
         op isa ReactiveKernels._AuthoredScanOp) || continue
        push!(parts, _generated_code_text(op.kernel))
    end
    join(parts, "\n")
end
_unguarded(kernel) = (code = _generated_code_text(kernel);
    !occursin("_authored_plate_is_axis", code) &&
    # The guard's variable, not `_plate_first_cell`, which gives the first cell of a plate.
    !occursin(r"(?<!_)plate_first", code) &&
    !occursin("plate_previous", code))
# The generated body with gensym counters and the argument line removed: a
# bound port is a constant line instead of an argument.
# The generated body with gensym counters, recipe positions and the argument
# line removed: a bound port is a constants read instead of an argument.
_lowered_body(kernel) = [replace(line, r"#\d+" => "#", r"#op\d+" => "#op",
                                 r"__callables__\[\d+\]" => "__callables__[#]",
                                 r"__constants__\[\d+\]" => "xs")
    for line in split(string(code_expr(kernel)), '\n')
    if !startswith(line, "function") && !occursin(r"^\s*xs = ", line)]

@testset "authored plate native: bound plate arguments lower as their class" begin
    typed = prepare(_emitted_once_typed)
    for xs in (1:4, collect(1.0:4.0), (1.0, 2.0, 3.0, 4.0))
        kernel = prepare(_emitted_once_untyped; bound = (; xs))
        @test _unguarded(kernel)
        @test _emitted_count(kernel, r"0\.75") == 1
        @test kernel(0.5) == typed(collect(Float64, xs), 0.5)
    end
    # The live declared port checks its source type; the bound untyped port
    # has no such contract. Every line after that boundary check is identical.
    typed_check = first(code_expr(typed).args[2].args)
    @test typed_check isa Expr && typed_check.head === :call &&
          typed_check.args[1] === GlobalRef(ReactiveKernels, :_input_check) &&
          typed_check.args[2] isa QuoteNode &&
          typed_check.args[2].value isa ReactiveKernels._AuthoredInputCheck{Vector{Float64},:xs} &&
          typed_check.args[3] === :xs
    @test_throws MethodError typed(1:4, 0.5)
    @test _lowered_body(prepare(_emitted_once_untyped; bound = (; xs = collect(1.0:4.0)))) ==
          _lowered_body(typed)[2:end]
    # Every cell reads the one argument the plate runs over, so a live untyped
    # domain needs no guard either, whatever it turns out to be.
    untyped = prepare(_emitted_once_untyped)
    @test _unguarded(untyped)
    for xs in (1:4, collect(1.0:4.0), (1.0, 2.0, 3.0, 4.0), [1.0 3.0; 2.0 4.0])
        @test untyped(xs, 0.5) == typed(collect(Float64, vec(collect(xs))), 0.5)
    end
    @test untyped(2.0, 0.5) == typed([2.0], 0.5)

    # A bound scalar operand is a plate invariant. What the cells compute from
    # it alone is computed once, at binding.
    xs = collect(range(-1.0, 2.0; length = 7))
    for s in (1.7, fill(1.7))
        _EMITTED_ONCE_CALLS[] = 0
        kernel = prepare(_emitted_once_invariant; bound = (; s))
        @test _EMITTED_ONCE_CALLS[] == 1
        @test _unguarded(kernel)
        @test _callable_mentions(kernel, _emitted_once_log) == 0
        @test kernel(xs) ≈ sum(xs .* log(1.7))
        @test _EMITTED_ONCE_CALLS[] == 1
    end
    # Cells that read the scalar itself need no guard either. A rank-0 array
    # holds no axis, but is an array to its program (`rank0` below).
    scalar = prepare(_emitted_once_scaled; bound = (; s = 1.7))
    zerodim = prepare(_emitted_once_scaled; bound = (; s = fill(1.7)))
    @test _unguarded(scalar)
    @test scalar(xs) ≈ zerodim(xs) ≈ sum(xs .* 1.7)

    # A bound matrix operand lowers like a declared `Matrix`: a rank-2 axis
    # with no runtime axis test of its own, where the live untyped port keeps
    # one. (`x` is live and untyped, so the inner-plate pass leaves the
    # scale-only recipe in the cell.)
    x = [0.5, 1.5, 2.5]
    scale = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    scale_guard = "_authored_plate_is_axis(scale)"
    matrix = prepare(_bound_class_matrix; bound = (; scale))
    declared = prepare(_declared_class_matrix)
    @test !occursin(scale_guard, _generated_code_text(matrix))
    @test !occursin(scale_guard, _generated_code_text(declared))
    @test occursin(scale_guard, _generated_code_text(prepare(_bound_class_matrix)))
    @test matrix(x) ≈ declared(x, scale) ≈ sum(x .* (log.(scale) .+ 0.0625))

    # One residual per type through a cache: preparation may decide from the types of
    # the data (`reused for data of another type`, test_call_argument_checks.jl). A
    # length alone shares it.
    cache = PreparationCache()
    range_kernel = prepare!(cache, _emitted_once_untyped; bound = (; xs = 1:4))
    vector_kernel = prepare!(cache, _emitted_once_untyped; bound = (; xs = [0.25, 3.0]))
    tuple_kernel = prepare!(cache, _emitted_once_untyped; bound = (; xs = (0.25, 3.0)))
    longer_kernel = prepare!(cache, _emitted_once_untyped; bound = (; xs = [0.25, 3.0, 4.0]))
    @test vector_kernel.f === range_kernel.f && vector_kernel.ast !== range_kernel.ast
    @test longer_kernel.f === vector_kernel.f && longer_kernel.ast === vector_kernel.ast
    @test tuple_kernel.ast !== range_kernel.ast
    @test range_kernel(0.5) == typed(collect(1.0:4.0), 0.5)
    @test vector_kernel(0.5) == tuple_kernel(0.5) == typed([0.25, 3.0], 0.5)
    @test longer_kernel(0.5) == typed([0.25, 3.0, 4.0], 0.5)
    @test length(only(values(cache.bound)).templates) == 3

    cache = PreparationCache()
    first_scalar = prepare!(cache, _emitted_once_scaled; bound = (; s = 1.7))
    narrow_scalar = prepare!(cache, _emitted_once_scaled; bound = (; s = 2.5f0))
    rank0 = prepare!(cache, _emitted_once_scaled; bound = (; s = fill(1.7)))
    @test narrow_scalar.f === first_scalar.f && narrow_scalar.ast !== first_scalar.ast
    @test rank0.ast !== first_scalar.ast
    @test first_scalar(xs) ≈ rank0(xs) ≈ sum(xs .* 1.7)
    @test narrow_scalar(xs) ≈ sum(xs .* 2.5f0)
    # Rebinding a type seen earlier reuses its residual, also where that
    # residual reads a value computed at binding.
    @test prepare!(cache, _emitted_once_scaled; bound = (; s = 0.3)).ast === first_scalar.ast
    first_log = prepare!(cache, _emitted_once_invariant; bound = (; s = 1.7))
    second_log = prepare!(cache, _emitted_once_invariant; bound = (; s = 0.3))
    @test second_log.ast === first_log.ast
    @test second_log(xs) ≈ sum(xs .* log(0.3))
end

# --- per-cell reductions over a few host indices (snag plate-cell-gathe-94d4a929)
# A plate cell that superposes a few dose responses per observation. The
# reporter authored it as vector temporaries (`observation .- shifts`,
# `max.(row, 1)`, a gather, a mask, a fused product, `sum`): every temporary is
# an ordinary per-cell Julia allocation, so the prepared plate allocated ~336 B
# per cell and ran ~50× slower than a hand loop. A scalar generator over the
# per-dose index is allocation-free natively, with either plan representation behind a
# per-dose accessor: index arithmetic on host data for the lattice plan, and the
# one-element reduction `sum(view(row, i:i))` for a stored row.
struct _PlateGatherLattice
    shifts::Vector{Int}
    nobs::Int
end
struct _PlateGatherExact
    rows::Matrix{Int}
end
_plate_gather_domain(plan::_PlateGatherLattice) = collect(1:plan.nobs)
_plate_gather_domain(plan::_PlateGatherExact) = eachrow(plan.rows)
_plate_gather_slots(plan::_PlateGatherLattice) = eachindex(plan.shifts)
_plate_gather_slots(plan::_PlateGatherExact) = axes(plan.rows, 2)
_plate_gather_index(observation, plan::_PlateGatherLattice, i) =
    observation - plan.shifts[i]
_plate_gather_index(row, ::_PlateGatherExact, i) = sum(view(row, i:i))

@kernel authored_gather_generator_plate(plan, units, weights) = begin
    observations = _plate_gather_domain(plan)
    concentration::Vector{Float64} = plate(observations) do observation
        sum(ifelse(_plate_gather_index(observation, plan, i) > 0,
                   units[max(_plate_gather_index(observation, plan, i), 1)] *
                       weights[i], 0.0)
            for i in _plate_gather_slots(plan))
    end
    return concentration
end

# The reporter's vector-temporary cell, kept as the value reference and as the
# allocation control this testset contrasts against.
_plate_gather_row(row, response, amounts) =
    sum(response[max.(row, 1)] .* (row .> 0) .* amounts)
@kernel authored_gather_broadcast_plate(plan, units, weights) = begin
    observations = collect(1:plan.nobs)
    concentration::Vector{Float64} = plate(observations) do observation
        row = observation .- plan.shifts
        _plate_gather_row(row, units, weights)
    end
    return concentration
end

# Function barrier so `@allocated` measures the kernel, not global-ref boxing.
_plate_gather_allocated(k, plan, units, weights) = @allocated k(plan, units, weights)
@noinline _plate_gather_output(n) = Vector{Float64}(undef, n)
_plate_gather_output_bytes(n) = @allocated _plate_gather_output(n)

@testset "authored plate block: per-cell generator reduction over host indices" begin
    shifts = [0, 40, 100]
    weights = [3.0, 1.5, 0.25]
    generator = prepare(authored_gather_generator_plate)
    broadcast_cell = prepare(authored_gather_broadcast_plate)
    # Bytes per call at two lane counts: the growth between them is the
    # per-cell cost, independent of the fixed call overhead.
    bytes = Dict{Tuple{Symbol,Int},Int}()
    for nobs in (257, 513)
        lattice = _PlateGatherLattice(shifts, nobs)
        exact = _PlateGatherExact([o - s for o in 1:nobs, s in shifts])
        units = collect(range(0.5, 2.0; length = nobs))
        expected = [sum(o - s > 0 ? units[o - s] * w : 0.0
                        for (s, w) in zip(shifts, weights)) for o in 1:nobs]
        @test generator(lattice, units, weights) ≈ expected
        @test generator(exact, units, weights) ≈ expected
        @test broadcast_cell(lattice, units, weights) ≈ expected
        _plate_gather_allocated(generator, lattice, units, weights)
        _plate_gather_allocated(generator, exact, units, weights)
        _plate_gather_allocated(broadcast_cell, lattice, units, weights)
        bytes[(:lattice, nobs)] = _plate_gather_allocated(generator, lattice, units, weights)
        bytes[(:exact, nobs)] = _plate_gather_allocated(generator, exact, units, weights)
        bytes[(:broadcast, nobs)] = _plate_gather_allocated(broadcast_cell, lattice, units, weights)
    end
    growth(kind) = bytes[(kind, 513)] - bytes[(kind, 257)]
    # Measured, because the allocator can round an array's size up, as macOS does.
    _plate_gather_output_bytes(1)
    per_cell_output = _plate_gather_output_bytes(513) - _plate_gather_output_bytes(257)
    # Lattice: the output plus the `collect(1:nobs)` domain recipe grow with
    # the lane count; exact rows (`eachrow` is lazy): the output only. Nothing
    # per cell in either case.
    @test growth(:lattice) <= 2 * per_cell_output + 64
    @test growth(:exact) <= per_cell_output + 64
    # The vector-temporary cell allocates several small arrays per cell.
    @test growth(:broadcast) > 100 * (513 - 257)
end

# --- the natural superposition cell (snag one-natural-supe-39da86a4)
# The concentration at observation t is the sum, over the doses already given,
# of the dose weight times the unit response at the lag since that dose. Two
# natural spellings state exactly that: the unit response extended by zero
# before its dose (`get(units, lag, 0.0)`, Base's total gather), and the sum
# over the doses given (a filtered generator). Both are ordinary Julia.
# One graph serves both plan types through dispatching helpers: its domain port
# carries no declared type, and the native lowering schedules it from the
# concrete value it receives.
struct _NaturalSupLattice
    shifts::Vector{Int}
    nobs::Int
end
struct _NaturalSupExact
    rows::Matrix{Int}
end
_natural_sup_domain(plan::_NaturalSupLattice) = 1:plan.nobs
_natural_sup_domain(plan::_NaturalSupExact) = eachrow(plan.rows)
_natural_sup_doses(plan::_NaturalSupLattice) = eachindex(plan.shifts)
_natural_sup_doses(plan::_NaturalSupExact) = axes(plan.rows, 2)
_natural_sup_lag(t, plan::_NaturalSupLattice, j) = t - plan.shifts[j]
_natural_sup_lag(row, ::_NaturalSupExact, j) = row[j]

@kernel natural_sup_get(plan, units, weights) = begin
    observations::UnitRange{Int} = 1:plan.nobs
    concentration::Vector{Float64} = plate(observations) do t
        sum(weights[j] * get(units, t - plan.shifts[j], 0.0) for j in eachindex(plan.shifts); init = 0.0)
    end
    return concentration
end
@kernel natural_sup_filter(plan, units, weights) = begin
    observations::UnitRange{Int} = 1:plan.nobs
    concentration::Vector{Float64} = plate(observations) do t
        sum(weights[j] * units[t - plan.shifts[j]] for j in eachindex(plan.shifts) if t > plan.shifts[j]; init = 0.0)
    end
    return concentration
end
@kernel natural_sup_one_graph(plan, units, weights) = begin
    observations = _natural_sup_domain(plan)
    concentration::Vector{Float64} = plate(observations) do t
        sum(weights[j] * get(units, _natural_sup_lag(t, plan, j), 0.0) for j in _natural_sup_doses(plan); init = 0.0)
    end
    return concentration
end
# The same one-graph cell with the domain port declared, the per-plan-type
# split this graph replaces; the allocation control below.
@kernel natural_sup_lattice_typed(plan, units, weights) = begin
    observations::UnitRange{Int} = 1:plan.nobs
    concentration::Vector{Float64} = plate(observations) do t
        sum(weights[j] * get(units, _natural_sup_lag(t, plan, j), 0.0) for j in _natural_sup_doses(plan); init = 0.0)
    end
    return concentration
end

_natural_sup_allocated(k, plan, units, weights) = @allocated k(plan, units, weights)
_natural_sup_slots(s) = eachindex(s)
# Slack for the cross-kernel allocation comparisons below. Exact byte identity
# between differently-lowered kernels is not portable: Windows Julia 1.13.1
# measured +32/+48 B for the undeclared-domain kernel against the declared one
# (CI run 36811107488; the declared baseline itself reads 2183 B there against
# 2184 B on Linux), while both execute identical allocation sequences on Linux.
# The slack absorbs such platform constants while keeping the documented
# regressions detectable: the 304 B runtime marker and any per-cell allocation
# (at least 16 B per observation here).
_natural_sup_parity_margin = 128

@testset "authored plate block: natural superposition cell (get, filtered sum, one graph)" begin
    nobs = 257
    units = collect(range(0.5, 2.0; length = nobs))
    kernels = map(prepare, (natural_sup_get, natural_sup_filter, natural_sup_one_graph,
                            natural_sup_lattice_typed))
    get_cell, filter_cell, one_graph, typed = kernels
    for shifts in ([0, 40, 100], [3, 3, 250], Int[])
        weights = collect(range(0.75, 1.5; length = length(shifts)))
        expected = [sum((t > s ? w * units[t - s] : 0.0 for (s, w) in zip(shifts, weights));
                        init = 0.0) for t in 1:nobs]
        lattice = _NaturalSupLattice(shifts, nobs)
        exact = _NaturalSupExact([max(t - s, 0) for t in 1:nobs, s in shifts])
        @test get_cell(lattice, units, weights) == expected
        @test filter_cell(lattice, units, weights) == expected
        @test one_graph(lattice, units, weights) == expected
        @test one_graph(exact, units, weights) == expected
        @test typed(lattice, units, weights) == expected
    end

    # The undeclared domain schedules like the declared one: the output is the
    # only allocation, on both plan types (before, the runtime axis marker
    # allocated 304 B per call and every cell carried the axis-changed guard).
    shifts = [0, 40, 100]
    weights = [3.0, 1.5, 0.25]
    lattice = _NaturalSupLattice(shifts, nobs)
    exact = _NaturalSupExact([max(t - s, 0) for t in 1:nobs, s in shifts])
    for (k, plan) in ((one_graph, lattice), (one_graph, exact), (typed, lattice))
        _natural_sup_allocated(k, plan, units, weights)
    end
    output_bytes = _natural_sup_allocated(typed, lattice, units, weights)
    # A per-cell allocation would add at least 16 B per observation.
    @test output_bytes < 2 * sizeof(Float64) * nobs
    # Bounded parity (slack above): the undeclared domain adds no per-call
    # scheduling allocation on either plan type.
    @test _natural_sup_allocated(one_graph, lattice, units, weights) <=
          output_bytes + _natural_sup_parity_margin
    @test _natural_sup_allocated(one_graph, exact, units, weights) <=
          output_bytes + _natural_sup_parity_margin
end

# Dose-outer lowering of a gathered generator sum (`_KernelReduction`). The
# control reads through an alias of `get` that the lowering does not recognize,
# so it keeps the observation-outer cell loop; every value must match it
# bitwise, including the NaN an infinite weight makes outside the window.
const _dose_outer_fetch = Base.get
@kernel dose_outer_cell(plan, units, weights) = begin
    observations = _natural_sup_domain(plan)
    concentration::Vector{Float64} = plate(observations) do t
        sum(weights[j] * get(units, _natural_sup_lag(t, plan, j), 0.0) for j in eachindex(weights); init = 0.0)
    end
    total = sum(concentration)
    return concentration, total
end
@kernel dose_outer_control(plan, units, weights) = begin
    observations = _natural_sup_domain(plan)
    concentration::Vector{Float64} = plate(observations) do t
        sum(weights[j] * _dose_outer_fetch(units, _natural_sup_lag(t, plan, j), 0.0) for j in eachindex(weights); init = 0.0)
    end
    total = sum(concentration)
    return concentration, total
end
# An `Int` seed against `Float64` terms changes the accumulator type after the
# first dose: the lowering keeps the cell loop.
@kernel dose_outer_int_seed(plan, units, weights) = begin
    observations = _natural_sup_domain(plan)
    concentration = plate(observations) do t
        sum(weights[j] * get(units, _natural_sup_lag(t, plan, j), 0.0) for j in eachindex(weights); init = 0)
    end
    return concentration
end
# A dose loop whose range reads the cell is not a plate invariant.
@kernel dose_outer_cell_range(plan, units, weights) = begin
    observations = _natural_sup_domain(plan)
    concentration::Vector{Float64} = plate(observations) do t
        sum(weights[j] * get(units, _natural_sup_lag(t, plan, j), 0.0) for j in 1:min(t, length(weights)); init = 0.0)
    end
    return concentration
end
# The callables table holds a generator sum's parts (`_KernelReduction`) at
# the cell's position.
_dose_outer_reductions(kernel) = count(op -> op isa ReactiveKernels._KernelReduction,
                                       kernel.callables)
_dose_outer_same(a, b) = length(a) == length(b) && all(map(===, a, b))

@testset "authored plate block: a gathered generator sum runs dose-outer, bitwise" begin
    cell, control = prepare(dose_outer_cell), prepare(dose_outer_control)
    @test _dose_outer_reductions(cell) == 1
    @test _dose_outer_reductions(control) == 0
    # The filtered sum skips the term (and its index): no dose-outer parts.
    @test _dose_outer_reductions(prepare(natural_sup_filter)) == 0
    nobs = 257
    for (shifts, weights, nunits) in (
            ([0, 40, 100], [3.0, 1.5, 0.25], nobs),
            ([3, 3, 250], [0.75, -1.0, 2.0], nobs),
            ([300, 0], [1.0, 2.0], nobs),               # a dose after the horizon
            ([-5, 10], [1.0, 2.0], nobs),               # lags past the response
            ([0, 40], [-0.0, Inf], nobs),               # NaN outside the window
            ([0, 40, 100], [3.0, 1.5, 0.25], 50),       # a shorter response
            ([0, 40], [1.0, 2.0], 0),                   # an empty response
            (Int[], Float64[], nobs))
        units = nunits == 0 ? Float64[] : collect(range(0.5, 2.0; length = nunits))
        lattice = _NaturalSupLattice(shifts, nobs)
        exact = _NaturalSupExact([max(t - s, 0) for t in 1:nobs, s in shifts])
        for plan in (lattice, exact)
            got, expected = cell(plan, units, weights), control(plan, units, weights)
            @test _dose_outer_same(got[1], expected[1])
            @test got[2] === expected[2]
        end
    end
    # The authored values, for the plain cases.
    units = collect(range(0.5, 2.0; length = nobs))
    shifts, weights = [3, 3, 250], [0.75, -1.0, 2.0]
    @test cell(_NaturalSupLattice(shifts, nobs), units, weights)[1] ==
          [sum((t > s ? w * units[t - s] : 0.0 for (s, w) in zip(shifts, weights)); init = 0.0)
           for t in 1:nobs]
    # An empty plate.
    @test cell(_NaturalSupLattice([0, 4], 0), units, [1.0, 2.0]) == (Float64[], 0.0)
    # Not split, same values: a non-`Vector` response, an `Int` seed, a dose
    # range that reads the cell.
    lattice = _NaturalSupLattice([0, 40, 100], nobs)
    weights = [3.0, 1.5, 0.25]
    @test _dose_outer_same(cell(lattice, view(units, :), weights)[1],
                           control(lattice, view(units, :), weights)[1])
    int_seed = prepare(dose_outer_int_seed)
    @test _dose_outer_reductions(int_seed) == 1
    @test int_seed(lattice, units, weights) == control(lattice, units, weights)[1]
    @test _dose_outer_reductions(prepare(dose_outer_cell_range)) == 1
    @test prepare(dose_outer_cell_range)(lattice, units, weights) ==
          [sum((w * get(units, t - s, 0.0) for (s, w) in
                Iterators.take(zip(lattice.shifts, weights), min(t, 3))); init = 0.0)
           for t in 1:nobs]
    # The output is the only allocation, as for the cell loop (bounded parity,
    # same slack: the two lowerings differ, so exact identity is not portable).
    _natural_sup_allocated(cell, lattice, units, weights)
    _natural_sup_allocated(control, lattice, units, weights)
    @test _natural_sup_allocated(cell, lattice, units, weights) <=
          _natural_sup_allocated(control, lattice, units, weights) +
          _natural_sup_parity_margin
end

# A domain with two axes runs the same passes over its Cartesian cells
# (`_plate_cells`), in coordinate order.
@kernel dose_outer_grid(observations, shifts, units, weights) = begin
    concentration = plate(observations) do t
        sum(weights[j] * get(units, t - shifts[j], 0.0) for j in eachindex(weights); init = 0.0)
    end
    total = sum(concentration)
    return concentration, total
end
@kernel dose_outer_grid_control(observations, shifts, units, weights) = begin
    concentration = plate(observations) do t
        sum(weights[j] * _dose_outer_fetch(units, t - shifts[j], 0.0) for j in eachindex(weights); init = 0.0)
    end
    total = sum(concentration)
    return concentration, total
end

@testset "authored plate block: dose-outer over a two-axis domain" begin
    grid, control = prepare(dose_outer_grid), prepare(dose_outer_grid_control)
    @test _dose_outer_reductions(grid) == 1
    units = collect(range(0.5, 2.0; length = 200))
    for (shifts, weights) in (([0, 40, 100], [3.0, 1.5, 0.25]), ([0, 40], [-0.0, Inf]))
        observations = reshape(collect(1:255), 15, 17)
        got, expected = grid(observations, shifts, units, weights),
                        control(observations, shifts, units, weights)
        @test size(got[1]) == (15, 17)
        @test _dose_outer_same(vec(got[1]), vec(expected[1]))
        @test got[2] === expected[2]
    end
end

# Coefficient-outer lowering of an `evalpoly(x, c)` cell over shared
# coefficients (snags native-lowering-948c4ab6, evalpoly-per-cel-cea5fcf5).
# Base's `evalpoly` over a vector is a per-cell runtime Horner loop; the
# lowering runs chunks of cells side by side, their accumulators in registers
# across the coefficients (`_plate_evalpoly_chunks!`), with Base's operations
# in Base's order. The control calls the same `evalpoly` through a function
# the lowering does not recognize, so it keeps the cell loop.
_plate_horner(x, c) = evalpoly(x, c)
@kernel evalpoly_cell(xs, c) = begin
    ys = plate(xs) do x
        evalpoly(x, c)
    end
    total = sum(ys)
    return ys, total
end
@kernel evalpoly_cell_reordered(xs, c) = begin
    ys = plate(Ref(c), xs) do c, x
        evalpoly(x, c)
    end
    return ys
end
@kernel evalpoly_control(xs, c) = begin
    ys = plate(xs) do x
        _plate_horner(x, c)
    end
    total = sum(ys)
    return ys, total
end
# `x` read beside a second lane: a one-element `xs` expands to `ws`'s axes.
@kernel evalpoly_cell_expanded(xs, ws, c) = begin
    ys = plate(xs, ws) do x, w
        evalpoly(x, c) + 0 * w
    end
    return ys
end
_evalpoly_lowered(kernel) = occursin("_plate_evalpoly_ready", string(code_expr(kernel)))

@testset "authored plate block: an evalpoly cell over shared coefficients runs coefficient-outer" begin
    cell, control = prepare(evalpoly_cell), prepare(evalpoly_control)
    @test _evalpoly_lowered(cell)
    @test !_evalpoly_lowered(control)
    @test _evalpoly_lowered(prepare(evalpoly_cell_reordered))
    coefficients = [1.0, -0.25, 0.125, 0.3, -0.07, 0.011, 2.5e-3, -4.0e-4, 1.0e-5, 3.0e-6, -7.0e-7]
    # Lengths around the chunk, and degrees down to a constant.
    chunk = ReactiveKernels._PLATE_HORNER_CHUNK
    lengths = (0, 1, chunk - 1, chunk, chunk + 1, 2chunk - 1, 2chunk + 1, 255, 1000)
    for n in lengths, c in (coefficients, coefficients[1:2], [2.5])
        xs = [1 / (k + 0.5) for k in 0:n-1]
        got, expected = cell(xs, c), control(xs, c)
        @test got[1] == expected[1] == evalpoly.(xs, Ref(c))
        @test got[2] === expected[2]
        @test prepare(evalpoly_cell_reordered)(xs, c) == expected[1]
    end
    xs = collect(range(-2.0, 2.0; length = 300))
    # Not lowered, same values: integer coefficients (the seed's type is not
    # the cell's), a tuple (Base's unrolled method), a two-axis domain.
    @test cell(xs, [1, 2, 3])[1] == evalpoly.(xs, Ref([1, 2, 3]))
    @test cell(xs, Tuple(coefficients))[1] == evalpoly.(xs, Ref(Tuple(coefficients)))
    grid = reshape(xs, 15, 20)
    @test cell(grid, coefficients)[1] == evalpoly.(grid, Ref(coefficients))
    # A one-based view is lowered like a vector.
    @test cell(xs, view(coefficients, 2:6))[1] == evalpoly.(xs, Ref(view(coefficients, 2:6)))
    # Base evaluates a complex `x` with its own recurrence, so it keeps the
    # cell loop; a real `x` over complex coefficients is Horner's and lowered.
    zs = complex.(xs, reverse(xs) ./ 3)
    zc = complex.(coefficients, 0.1 .* reverse(coefficients))
    @test cell(zs, zc)[1] == evalpoly.(zs, Ref(zc))
    @test cell(xs, zc)[1] == evalpoly.(xs, Ref(zc))
    # An `x` expanded from one element is not read directly; same values.
    expanded = prepare(evalpoly_cell_expanded)
    @test expanded([0.3], xs, coefficients) == fill(evalpoly(0.3, coefficients), length(xs))
    @test expanded(xs, [1.0], coefficients) == evalpoly.(xs, Ref(coefficients))
    # Base's errors: empty coefficients have no `c[end]`.
    @test_throws BoundsError cell(xs, Float64[])
    @test cell(Float64[], Float64[]) == (Float64[], 0.0)
    # The output is the only allocation, as for the cell loop.
    allocated(k, xs, c) = @allocated k(xs, c)
    allocated(cell, xs, coefficients)
    allocated(control, xs, coefficients)
    @test allocated(cell, xs, coefficients) <= allocated(control, xs, coefficients) +
                                                _natural_sup_parity_margin
    # The kernel calls the chunked helper, whose chunk runs as vector
    # operations across its cells.
    @test occursin("_plate_evalpoly_chunks!", _plate_entry_llvm(cell, xs, coefficients))
    if Sys.ARCH in (:x86_64, :aarch64)
        chunk_llvm = sprint(io -> InteractiveUtils.code_llvm(io,
            ReactiveKernels._plate_evalpoly_chunk!,
            Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}, Int, Float64, Int,
                  Val{chunk}}; debuginfo = :none))
        if _VECTOR_CODEGEN
            @test occursin(r"<\d+ x double>", chunk_llvm)
        else
            @test_skip occursin(r"<\d+ x double>", chunk_llvm)
        end
    end
end

# Plates that only feed a lockstep scan run strip by strip with it (snag
# native-lowering-948c4ab6): `_PLATE_STRIP` cells of every such plate, then the
# scan's steps over them, so no plate output is stored at full length. A
# domain that is not a vector (here a tuple) keeps the materialized plates.
# `muladd` leaves contraction to the compiler, so the two lowerings agree to
# rounding.
using ReactiveKernels: scan
@kernel strip_recurrence(steps, pa, pb, q, ea, eb, ca, cb, g0, a0, b0) = begin
    xs = plate(steps) do k
        1 / (k + 0.5)
    end
    sa = plate(xs) do x
        evalpoly(x, pa)
    end
    sb = plate(xs) do x
        evalpoly(x, pb)
    end
    ratio = plate(xs) do x
        evalpoly(x, q)
    end
    out = scan(sa, sb, ratio;
               init = (g = g0, a = a0, b = b0)) do carry, pa_k, pb_k, q_k
        a = muladd(ea, carry.a, carry.g * pa_k)
        b = muladd(eb, carry.b, carry.g * pb_k)
        ((g = carry.g * q_k, a = a, b = b), ca * a + cb * b)
    end
    return out
end
# The same recurrence with a second, ordinary sequence in lockstep.
@kernel strip_lockstep(steps, weights, pa) = begin
    xs = plate(steps) do k
        1 / (k + 0.5)
    end
    sa = plate(xs) do x
        evalpoly(x, pa)
    end
    out = scan(sa, weights; init = 0.0) do carry, s, w
        next = muladd(w, carry, s)
        (next, next)
    end
    return out
end
# Not strip-fused: an init-including scan, and a plate whose output is also summed.
@kernel strip_include_init(steps, pa) = begin
    sa = plate(steps) do k
        evalpoly(1 / (k + 0.5), pa)
    end
    out = scan(sa; init = 0.0, include_init = true) do carry, s
        (carry + s, carry + s)
    end
    return out
end
@kernel strip_shared_output(steps, pa) = begin
    sa = plate(steps) do k
        evalpoly(1 / (k + 0.5), pa)
    end
    total = sum(sa)
    out = scan(sa; init = 0.0) do carry, s
        (carry + s, carry + s)
    end
    return out, total
end
function _strip_reference(steps, pa, pb, q, ea, eb, ca, cb, g, a, b)
    out = Float64[]
    for k in steps
        x = 1 / (k + 0.5)
        a = muladd(ea, a, g * evalpoly(x, pa))
        b = muladd(eb, b, g * evalpoly(x, pb))
        push!(out, ca * a + cb * b)
        g *= evalpoly(x, q)
    end
    out
end
_strip_fused(kernel) = occursin("_plate_strip_ready", string(code_expr(kernel)))

@testset "authored plate block: plates that only feed a scan run strip by strip" begin
    kernel = prepare(strip_recurrence)
    @test _strip_fused(kernel)
    @test _strip_fused(prepare(strip_lockstep))
    @test !_strip_fused(prepare(strip_include_init))
    @test !_strip_fused(prepare(strip_shared_output))
    pa = [1.0, 0.3, -0.2, 0.05, 0.01]
    pb = [0.8, -0.1, 0.04]
    q = [0.99, 0.002, -0.001]
    coefficients = (pa, pb, q, exp(-0.01), exp(-0.12), 0.3, 0.7, 1.0, 0.0, 0.0)
    for n in (0, 1, 127, 128, 129, 257, 1000)
        steps = 0:n-1
        got = kernel(steps, coefficients...)
        expected = _strip_reference(steps, coefficients...)
        @test length(got) == n
        @test isapprox(got, expected; rtol = 1e-13)
        # The materialized lowering (a tuple domain) agrees.
        # (An empty tuple is type-erased and has no reduction identity.)
        1 <= n <= 300 && @test isapprox(got, kernel(Tuple(steps), coefficients...); rtol = 1e-13)
        # Tuple coefficients take Base's unrolled `evalpoly` in the same strips.
        @test isapprox(kernel(steps, Tuple(pa), Tuple(pb), Tuple(q), coefficients[4:end]...),
                       expected; rtol = 1e-13)
    end
    # A second sequence in lockstep reads the same steps.
    steps, weights = 0:299, collect(range(0.1, 0.9; length = 300))
    lockstep = prepare(strip_lockstep)
    expected = accumulate((c, (s, w)) -> muladd(w, c, s),
                          zip(evalpoly.(1 ./ (steps .+ 0.5), Ref(pa)), weights); init = 0.0)
    @test isapprox(lockstep(steps, weights, pa), expected; rtol = 1e-13)
    @test_throws DimensionMismatch lockstep(steps, weights[1:end-1], pa)
    # Not strip-fused, same values as authored.
    @test prepare(strip_include_init)(0:9, pa) ==
        [0.0; cumsum(evalpoly.(1 ./ ((0:9) .+ 0.5), Ref(pa)))]
    shared = prepare(strip_shared_output)(0:9, pa)
    @test shared[1] == cumsum(evalpoly.(1 ./ ((0:9) .+ 0.5), Ref(pa)))
    # No full-length intermediates: the output plus strip buffers, against the
    # four full-length plate outputs of the materialized lowering.
    steps = 0:6527
    allocated(k, steps) = @allocated k(steps, coefficients...)
    allocated(kernel, steps)
    @test allocated(kernel, steps) < 2 * sizeof(Float64) * length(steps)
end

# A plain scan step's carry-independent statements that read the step's
# elements run as one-cell plates in the scan's strip region (snag
# native-lowering-948c4ab6): the step reads their values from the strip.
# Statements that read the carry, and values that are not concrete numbers,
# stay in the step.
@kernel fission_recurrence(steps, pa, pb, q, ea, eb, ca, cb, g0, a0, b0) = begin
    out = scan(steps;
               init = (g = g0, a = a0, b = b0)) do carry, k
        x = 1 / (k + 0.5)
        pa_k = evalpoly(x, pa)
        pb_k = evalpoly(x, pb)
        q_k = evalpoly(x, q)
        a = muladd(ea, carry.a, carry.g * pa_k)
        b = muladd(eb, carry.b, carry.g * pb_k)
        ((g = carry.g * q_k, a = a, b = b), ca * a + cb * b)
    end
    return out
end
# A hoisted value that is a tuple keeps the step as authored.
@kernel fission_tuple_value(steps, w) = begin
    out = scan(steps; init = 0.0) do carry, k
        pair = (k * w, k + w)
        (carry + pair[1] * pair[2], carry)
    end
    return out
end
_fission_hoisted(kernel) = occursin("scan_hoisted", string(code_expr(kernel)))

@testset "authored scan: carry-independent step statements run in the strip region" begin
    kernel = prepare(fission_recurrence)
    @test _fission_hoisted(kernel)
    @test _strip_fused(kernel)
    pa = [1.0, 0.3, -0.2, 0.05, 0.01]
    pb = [0.8, -0.1, 0.04]
    q = [0.99, 0.002, -0.001]
    coefficients = (pa, pb, q, exp(-0.01), exp(-0.12), 0.3, 0.7, 1.0, 0.0, 0.0)
    for n in (0, 1, 127, 128, 129, 257, 1000)
        steps = 0:n-1
        expected = _strip_reference(steps, coefficients...)
        got = kernel(steps, coefficients...)
        @test length(got) == n
        @test isapprox(got, expected; rtol = 1e-13)
        @test isapprox(kernel(steps, Tuple(pa), Tuple(pb), Tuple(q), coefficients[4:end]...),
                       expected; rtol = 1e-13)
    end
    # Without a fold, the step stays as authored (cheap carry-independent work
    # already runs beside the carry chain).
    @test !_fission_hoisted(prepare(fission_tuple_value))
    tuple_kernel = prepare(fission_tuple_value)
    @test tuple_kernel(0:9, 0.5) ==
          [sum((k * 0.5) * (k + 0.5) for k in 0:j-1; init = 0.0) for j in 0:9]
    # The output plus strip buffers only.
    steps = 0:6527
    allocated(k, steps) = @allocated k(steps, coefficients...)
    allocated(kernel, steps)
    @test allocated(kernel, steps) < 2 * sizeof(Float64) * length(steps)
end

# A gather-free generator sum whose term is plain arithmetic runs fold-outer
# over tiles of cells (snag native-lowering-948c4ab6, todo 16mekxc): one pass
# over a tile per element, each cell accumulating `add_sum` in the authored
# order. The control calls a function the lowering does not recognize, so it
# keeps the cell loop; every value must match it bitwise. A term that calls
# anything but Base's arithmetic (`exp` here) keeps the cell loop.
_fold_sum_div(a, b) = a / b
@kernel fold_sum_cell(ts, w, s) = begin
    out::Vector{Float64} = plate(ts) do t
        sum(w[j] / (t + s[j]) for j in eachindex(w); init = 0.0)
    end
    total = sum(out)
    return out, total
end
@kernel fold_sum_control(ts, w, s) = begin
    out::Vector{Float64} = plate(ts) do t
        sum(_fold_sum_div(w[j], t + s[j]) for j in eachindex(w); init = 0.0)
    end
    total = sum(out)
    return out, total
end
# A tuple or two-axis domain keeps the cell loop.
@kernel fold_sum_any(ts, w, s) = begin
    out = plate(ts) do t
        sum(w[j] / (t + s[j]) for j in eachindex(w); init = 0.0)
    end
    return out
end
@kernel fold_sum_exp(ts, w, s) = begin
    out::Vector{Float64} = plate(ts) do t
        sum(w[j] * exp(-(t - s[j])^2) for j in eachindex(w); init = 0.0)
    end
    return out
end
# The guarded gather of §4e's traceable spelling: arithmetic, comparisons,
# `ifelse`, `max` and indexing.
@kernel fold_sum_guard(ti, w, s, u) = begin
    out::Vector{Float64} = plate(ti) do t
        sum(ifelse(t - s[j] > 0, u[max(t - s[j], 1)] * w[j], 0.0) for j in eachindex(w); init = 0.0)
    end
    return out
end
# An `Int` seed against `Float64` terms changes the accumulator type after the
# first element, and a range that reads the cell is not shared by every cell:
# both keep the cell loop.
@kernel fold_sum_int_seed(ts, w, s) = begin
    out = plate(ts) do t
        sum(w[j] / (t + s[j]) for j in eachindex(w); init = 0)
    end
    return out
end
@kernel fold_sum_cell_range(ts, w, s) = begin
    out::Vector{Float64} = plate(ts) do t
        sum(w[j] / (t + s[j]) for j in 1:min(round(Int, t), length(w)); init = 0.0)
    end
    return out
end
@kernel fold_sum_range(n, w, s) = begin
    out::Vector{Float64} = plate(1:n) do k
        sum(w[j] / (k + s[j]) for j in eachindex(w); init = 0.0)
    end
    return out
end
# An arithmetic sum in a plain scan step is a fold the strip region runs.
@kernel fold_sum_scan(steps, w, s, decay) = begin
    out = scan(steps; init = 0.0) do carry, k
        r = sum(w[j] / (k + s[j]) for j in eachindex(w); init = 0.0)
        next = muladd(decay, carry, r)
        (next, next)
    end
    return out
end
_fold_sum_passes(kernel) = occursin("_plate_one_axis", string(code_expr(kernel)))

@testset "authored plate: an arithmetic generator sum runs fold-outer, bitwise" begin
    cell, control = prepare(fold_sum_cell), prepare(fold_sum_control)
    @test _dose_outer_reductions(cell) == 1
    @test _fold_sum_passes(cell)
    @test _dose_outer_reductions(control) == 0
    @test _dose_outer_reductions(prepare(fold_sum_exp)) == 0
    for n in (0, 1, 255, 256, 257, 1000), m in (0, 1, 3, 12)
        ts = n == 1 ? [0.1] : collect(range(0.1, 50.0; length = n))
        w, s = [0.5 + 0.1j for j in 1:m], [1.0 + 2.5j for j in 1:m]
        got, expected = cell(ts, w, s), control(ts, w, s)
        @test _dose_outer_same(got[1], expected[1])
        @test got[2] === expected[2]
    end
    w, s = [0.5, -0.25, 2.0], [1.0, 3.5, 6.0]
    ts = collect(range(0.1, 50.0; length = 300))
    expected = control(ts, w, s)[1]
    any_domain = prepare(fold_sum_any)
    @test _dose_outer_same(any_domain(ts, w, s), expected)
    @test _dose_outer_same(collect(any_domain(Tuple(ts[1:20]), w, s)), expected[1:20])
    @test _dose_outer_same(vec(any_domain(reshape(ts, 20, 15), w, s)), expected)
    @test _dose_outer_same(prepare(fold_sum_exp)(ts, w, s),
        [sum(w[j] * exp(-(t - s[j])^2) for j in eachindex(w); init = 0.0) for t in ts])
    int_seed = prepare(fold_sum_int_seed)
    @test _dose_outer_reductions(int_seed) == 1
    @test _dose_outer_same(int_seed(ts, w, s), expected)
    cell_range = prepare(fold_sum_cell_range)
    @test _dose_outer_same(cell_range(ts, w, s),
        [sum(w[j] / (t + s[j]) for j in 1:min(round(Int, t), length(w)); init = 0.0) for t in ts])
    ranged = prepare(fold_sum_range)
    @test _dose_outer_reductions(ranged) == 1
    @test _dose_outer_same(ranged(1000, w, s),
        [sum(w[j] / (k + s[j]) for j in eachindex(w); init = 0.0) for k in 1:1000])
    guard = prepare(fold_sum_guard)
    @test _dose_outer_reductions(guard) == 1
    ti, si, wi = collect(1:300), [1, 50, 120], [0.5, 0.25, 2.0]
    u = [exp(-0.01i) for i in 1:300]
    @test _dose_outer_same(guard(ti, wi, si, u),
        [sum(ifelse(t - si[j] > 0, u[max(t - si[j], 1)] * wi[j], 0.0) for j in eachindex(wi); init = 0.0)
         for t in ti])
end

@testset "authored scan: an arithmetic step sum runs in the strip region" begin
    kernel = prepare(fold_sum_scan)
    @test _fission_hoisted(kernel)
    w, s, decay = [0.5, -0.25, 2.0], [1.0, 3.5, 6.0], 0.9
    for n in (0, 1, 127, 128, 129, 1000)
        steps = 0:n-1
        carry = 0.0
        expected = Float64[]
        for k in steps
            carry = muladd(decay, carry, sum(w[j] / (k + s[j]) for j in eachindex(w); init = 0.0))
            push!(expected, carry)
        end
        @test isapprox(kernel(steps, w, s, decay), expected; rtol = 1e-13)
    end
end

module TraceableHelperFixtures
using ReactiveKernels
struct Lattice
    shifts::Vector{Int}
end
struct Exact end
"The observation's row under the plan's shifts."
@traceable row_index(t, p::Lattice, i) = t - p.shifts[i]
@traceable row_index(row, ::Exact, i) = row[i]
"The distance above the lower bound, or zero."
@traceable function clipped(x, lo = 0.0)::Float64
    y = x - lo
    if y > 0
        return y
    else
        return 0.0
    end
end
"The value scaled by the factor."
@traceable scaled(x::T, s) where {T<:Real} = s * x
# Trailing Vararg formals (snag traceable-on-a-v-e940f11c): the body reads the
# formal as the tuple of the trailing arguments.
"The arguments' total length."
@traceable function total_length(args::Vararg{Any,N}) where {N}
    sum(length, args; init = 0)
end
@traceable rest_count(x, rest...) = x + length(rest)
@traceable typed_rest(x, rest::Float64...) = x * prod(rest; init = 1.0)
@traceable bounded_rest(rest::Vararg{T,2}) where {T<:Real} = rest[1] - rest[2]
# An opaque in-place helper.
function superpose(plan::Lattice, units, weights, nobs)
    out = zeros(nobs)
    for (s, w) in zip(plan.shifts, weights), t in (s + 1):nobs
        out[t] += w * units[t - s]
    end
    out
end
plain_helper(plan, units, weights, nobs) = superpose(plan, units, weights, nobs)
end

@testset "@traceable: the method as written" begin
    H = TraceableHelperFixtures
    lattice = H.Lattice([0, 2, 5])
    # The native method is the authored one.
    @test H.row_index(7, lattice, 2) == 5
    @test H.row_index([4, 9, 1], H.Exact(), 2) == 9
    @test H.clipped(2.5, 1.0) === 1.5 && H.clipped(0.5, 1.0) === 0.0 && H.clipped(2.0) === 2.0
    @test H.scaled(2, 1.5) == 3.0
    # A preceding docstring documents the authored method.
    @test occursin("plan's shifts", string(@doc H.row_index))
    @test occursin("above the lower bound", string(@doc H.clipped))
    @test occursin("scaled by the factor", string(@doc H.scaled))
    # A whole recipe `x = f(ports...)` keeps a helper `f` as its raw operation,
    # `@traceable` or not.
    operation(ex) = ReactiveKernels._kernel_operation(
        ex, Symbol[ex.args[2:end]...], Set{Symbol}(ex.args[2:end]); mod = H)
    @test operation(:(superpose(plan, u, w, n))) === :superpose
    @test operation(:(row_index(t, p, i))) === :row_index
    @test operation(:(plain_helper(plan, u, w, n))) === :plain_helper
    # A trailing Vararg formal defines the method and records its source, with
    # the formal standing for the tuple of the trailing arguments.
    @test H.total_length([1, 2], [3], Int[]) == 3 && H.total_length() == 0
    @test H.rest_count(1.0) == 1.0 && H.rest_count(1.0, :a, "b") == 3.0
    @test H.typed_rest(2.0, 3.0, 4.0) == 24.0
    @test H.bounded_rest(5, 2) == 3
    @test occursin("total length", string(@doc H.total_length))
    source(f, types...) = ReactiveKernels._traceable_source(typeof(f), types...)
    s = source(H.total_length, Vector{Int}, Vector{Int}, Vector{Int})
    @test s[1] == (:args,) && s[6] === true
    @test s[4] == which(H.total_length, Tuple{Vector{Int},Vector{Int},Vector{Int}}).sig
    @test s[5] == (; N = 3)
    @test source(H.total_length)[5] == (; N = 0)
    @test source(H.rest_count, Float64)[1] == (:x, :rest)
    @test source(H.typed_rest, Float64, Float64, Float64)[6] === true
    @test source(H.typed_rest, Float64, Int) === nothing
    @test source(H.bounded_rest, Int, Int)[5] == (; T = Int)
    @test source(H.bounded_rest, Int, Int, Int) === nothing
    @test source(H.scaled, Int, Float64)[6] === false
    group(rest) = Expr(:tuple, rest...)
    @test ReactiveKernels._traceable_arguments(s, [:a, :b, :c], group) == [:((a, b, c))]
    @test ReactiveKernels._traceable_arguments(source(H.rest_count, Float64), [:x], group) ==
        [:x, :(())]
    @test ReactiveKernels._traceable_arguments(source(H.scaled, Int, Float64), [:x], group) ===
        nothing
    # Loud refusals.
    define(ex) = ReactiveKernels._traceable_definition(ex, H)
    @test_throws ArgumentError define(:(sum(x::Lattice) = 0))
    # Keywords (0.1.287) and body-level early returns (0.1.291) define a
    # method; a `return` inside a loop is still refused, as the docstring says.
    @test define(:(g(x; k = 1) = x)) isa Expr
    @test define(:(g(x) = (x > 0 && return 1; 2))) isa Expr
    @test_throws ArgumentError define(:(function g(x)
        for i in 1:3
            i > x && return i
        end
        0
    end))
    @test_throws ArgumentError define(:(g(x)))
    @test_throws ArgumentError define(:((x -> x)(y) = y))
end
