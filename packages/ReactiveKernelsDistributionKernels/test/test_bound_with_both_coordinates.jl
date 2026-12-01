# A cell that has a parameter of a law and that parameter's logarithm binds the
# law with both, and the law's ordinary density then takes neither a logarithm
# nor an exponential: it reads the two bound values. The exponential forward
# law is such a caller. It prepares the logarithm of every scale once and binds
# each of its steps × states × streams cells with the scale and its logarithm.
#
# A plan counts every bound argument of a cell as a recipe, so a law's route
# for the log coordinate, which reads one bound value, is one recipe cheaper
# than the ordinary route, which reads two, unless its cost says that it
# exponentiates. The laws state that cost through helper kernels (`_exp_link`
# for the conversion, `_reciprocal_link` for the reciprocal a density from the
# coordinate multiplies by, `_log_scale_residual` for a standardized value).
# This file reads the class from the laws' graphs, so a law that gains such a
# route is held to the same three bindings: both, the parameter alone, the
# coordinate alone, and the last also with one coordinate for every cell.
module BoundWithBothCoordinatesTests

using Test, ReactiveKernels
import ReactiveKernels as RK
import ReactiveKernelsDistributionKernels.DistributionKernelSources as Laws
import Distributions as D

_is_law(value) = value isa Union{RK._KernelObjectSkeleton,RK.KernelObjectSpec}

# The recipes between two owner ports of a law, as `(from, to, operation, cost)`.
# A law that still needs a kernel bound (`location_scale` itself) has no graph.
function _port_recipes(law)
    spec = try
        RK._kernel_object_full_spec(law)
        RK.kernel_spec(law)
    catch err
        err isa ArgumentError || rethrow()
        return NamedTuple[]
    end
    port = Dict{Any,Symbol}()
    for name in reverse(spec.port_order)
        port[RK.canon_id(spec.graph, spec.ports[name].id)] = name
    end
    found = NamedTuple[]
    for r in spec.graph.recipes
        r.effectful && continue
        length(r.inputs) == length(r.outputs) == 1 || continue
        from = get(port, RK.canon_id(spec.graph, only(r.inputs).id), nothing)
        to = get(port, RK.canon_id(spec.graph, only(r.outputs).id), nothing)
        (from === nothing || to === nothing) && continue
        push!(found, (; from, to, operation = RK._kernel_operation_identity(r), cost = r.cost))
    end
    found
end

# The class: every exported law with a conversion `parameter = exp(coordinate)`
# at a declared cost, as `(law, parameter, coordinate)`.
const CLASS = sort!([(name, r.to, r.from) for name in names(Laws)
    if Base.isexported(Laws, name) && _is_law(getfield(Laws, name))
    for r in _port_recipes(getfield(Laws, name)) if r.operation === exp && r.cost > 1])

# Per law: its other parameters and an observation.
const SETTINGS = Dict{Symbol,Any}(
    :exponential => ((;), 1.3),
    :normal => ((location = 0.3,), 0.7),
    :cauchy => ((location = 0.3,), 0.7),
    :laplace => ((location = 0.3,), 0.7),
    :logistic => ((location = 0.3,), 0.7),
    :student_t => ((nu = 4.0, location = 0.3), 0.7),
    :lognormal => ((location = 0.3,), 1.3),
    :gamma => ((shape = 2.5,), 1.3),
    :inverse_gaussian => ((lambda = 2.0,), 1.3),
)

# The laws whose density from the coordinate multiplies by a reciprocal (a
# reciprocal scale; the rate, for Gamma). The inverse Gaussian's density from
# its log mean reads the log ratio of the observation and the mean
# (`rk_expm1`): it takes no exponential of the coordinate and decides nothing.
_has_reciprocal(name) = name !== :inverse_gaussian

# How the ordinary density moves with a supplied logarithm that does not belong
# to the supplied parameter. A scale's logarithm is the density's normalizer.
# Gamma's density is written in its rate: `shape * log_rate` reads a supplied
# log rate, while a scale or mean supplied beside its own logarithm is turned
# into the rate by one quotient, and the logarithm of that rate is one recipe
# where reading the bound logarithm and adjusting it would be two.
function _slope(name, parameter)
    # The inverse Gaussian's ordinary density reads its mean alone.
    name === :inverse_gaussian && return 0.0
    name === :gamma || return -1.0
    parameter === :rate ? SETTINGS[:gamma][1].shape : 0.0
end

# The kernels declare their arrays and hand them to the plate, so a cell's
# arguments are the plate's own. A cell that reads its law's arguments by
# index from undeclared arrays computes them itself, and such a cell is
# evaluated whole, its checks first (RK 0.1.448): nothing is then shared among
# the cells, whatever the law. `pv` carries the parameter and `cv` the
# coordinate; the shared kernel takes one coordinate for every cell.
_cell_name(name, parameter, tag) = Symbol(:_cells_, name, :_, parameter, :_, tag)
for (name, parameter, coordinate) in CLASS
    haskey(SETTINGS, name) || continue
    alias = Symbol(:_law_, name)
    isdefined(@__MODULE__, alias) || @eval const $alias = Laws.$name
    others = Any[Expr(:kw, key, value) for (key, value) in pairs(SETTINGS[name][1])]
    for (tag, c, arguments, cell, bound) in (
            (:both, :(c::Vector{Float64}), (:x, :p, :c), (:xv, :pv, :cv),
                (parameter => :pv, coordinate => :cv)),
            (:parameter, :(c::Vector{Float64}), (:x, :p), (:xv, :pv), (parameter => :pv,)),
            (:coordinate, :(c::Vector{Float64}), (:x, :c), (:xv, :cv), (coordinate => :cv,)),
            (:shared, :(c::Float64), (:x,), (:xv,), (coordinate => :c,)))
        keywords = Any[Expr(:kw, key, value) for (key, value) in bound]
        call = Expr(:., Expr(:call, alias, Expr(:parameters, keywords..., others...)),
                    QuoteNode(:logpdf))
        body = Expr(:do, Expr(:call, :plate, arguments...),
            Expr(:->, Expr(:tuple, cell...), Expr(:block, :($call(xv)))))
        @eval @kernel $(_cell_name(name, parameter, tag))(x::Vector{Float64},
                p::Vector{Float64}, $c) = begin
            cells = $body
        end
    end
end

_prepared(name, parameter, tag) = prepare(extract(
    getfield(@__MODULE__, _cell_name(name, parameter, tag)); have = (:x, :p, :c), want = :cells))

# The selected plan of a prepared plate's cell, and its recipes.
function _cell_plan(prepared)
    plate = only(r for r in prepared.plan.recipes if r.op isa RK._AuthoredPlateOp)
    getfield(plate.op, :kernel).plan
end
_cell_recipes(prepared) = _cell_plan(prepared).recipes
# Whether a cell reads the argument `name` of its plate: its selected plan
# consumes that input.
function _reads(prepared, name::Symbol)
    cell = _cell_plan(prepared)
    have = Set(RK.canon_id(cell.graph, v.id) for v in cell.have)
    any(v -> v.name === name, RK._needed_have(cell.graph, cell, have))
end
# Whether a cell binds the law's port `port` to a value it computes and reads
# that binding: a selected recipe produces it.
_binds(prepared, port::Symbol) = any(
    r -> startswith(String(only(r.outputs).name), string("##", port, "_binding#")),
    _cell_recipes(prepared))
# Whether a cell converts a log coordinate: a recipe that is `exp` of one value,
# whatever it costs.
_converts(recipes) = any(r -> length(r.inputs) == 1 &&
    RK._kernel_operation_identity(r) === exp, recipes)
_converts(prepared::RK.PreparedKernel) = _converts(_cell_recipes(prepared))

include(joinpath(@__DIR__, "prepared_program_calls.jl"))
using .PreparedProgramCalls: decides_representable as _decides_representable,
    reciprocals as _reciprocals
_agrees(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-13)

@testset "the laws with a costed route for a log coordinate" begin
    # Every law that standardizes by a scale, the exponential law, Gamma in
    # each of its three coordinates, and the inverse Gaussian's mean.
    @test CLASS == sort!([(:cauchy, :scale, :log_scale), (:exponential, :scale, :log_scale),
        (:gamma, :mu, :log_mu), (:gamma, :rate, :log_rate), (:gamma, :scale, :log_scale),
        (:inverse_gaussian, :mu, :log_mu), (:laplace, :scale, :log_scale),
        (:logistic, :scale, :log_scale),
        (:lognormal, :scale, :log_scale), (:normal, :scale, :log_scale),
        (:student_t, :scale, :log_scale)])
    @test issubset(first.(CLASS), keys(SETTINGS))
    # The link the model generator asks for is the costed conversion.
    for (name, parameter, coordinate) in CLASS
        @test RK.kernel_input_port(getfield(Laws, name), parameter, exp) === coordinate
    end
end

@testset "$name bound with $parameter and $coordinate" for (name, parameter, coordinate) in
        filter(entry -> haskey(SETTINGS, first(entry)), CLASS)
    law = getfield(Laws, name)
    x = fill(SETTINGS[name][2], 5) .* [0.5, 0.8, 1.0, 1.4, 2.0]
    p = [0.5, 2.0, 1.3, 0.8, 4.0]
    other = [1.5, 0.25, 3.0, 0.6, 0.9]
    both = _prepared(name, parameter, :both)
    own = _prepared(name, parameter, :parameter)
    linked = _prepared(name, parameter, :coordinate)

    # A cell bound with both reads the parameter, and reads the supplied
    # logarithm wherever the ordinary density has a use for it: a logarithm
    # that belongs to another number moves the density by its slope.
    slope = _slope(name, parameter)
    @test _reads(both, :pv)
    @test _reads(both, :cv) == (slope != 0)
    @test !_converts(both)
    @test both(x, p, log.(other)) ≈ own(x, p, log.(p)) .+ slope .* (log.(other) .- log.(p)) rtol=1e-13
    slope == 0 || @test !isapprox(both(x, p, log.(other)), linked(x, p, log.(other)); rtol = 1e-3)

    # Each coordinate alone keeps its own route: the parameter alone takes no
    # exponential, and the log coordinate alone is never converted.
    @test _reads(own, :pv)
    @test !_converts(own)
    @test _reads(linked, :cv)
    @test !_converts(linked)
    @test linked(x, p, log.(p)) ≈ own(x, p, log.(p)) rtol=1e-13
    @test both(x, p, log.(p)) ≈ own(x, p, log.(p)) rtol=1e-13

    # The log coordinate alone takes the reciprocal its density multiplies by
    # (the rate, for Gamma), once per cell where the cells differ. The two
    # other bindings take none.
    parts = _reciprocals(linked)
    @test _has_reciprocal(name) ? !isempty(parts) && all(>(0), parts) : isempty(parts)
    @test isempty(_reciprocals(own))
    @test isempty(_reciprocals(both))

    # One log coordinate for every cell: the plate takes that reciprocal once,
    # before its cells, and no cell takes it again. Where the density's
    # selection reads the bound coordinate itself, the plate also decides once
    # whether the reciprocal is representable. (Gamma selects on its log rate,
    # which a scale or a mean supplies through one more recipe.)
    shared = _prepared(name, parameter, :shared)
    parts = _reciprocals(shared)
    @test _has_reciprocal(name) ? !isempty(parts) && all(==(0), parts) : isempty(parts)
    decided = _decides_representable(shared)
    @test isempty(decided) != _has_reciprocal(name)
    name === :gamma && parameter !== :rate || @test all(==(0), decided)
    for c in (log(p[1]), -800.0, 800.0)
        @test all(_agrees.(shared(x, p, c), linked(x, p, fill(c, 5))))
    end

    # One conversion of the log coordinate, at its declared cost. The law's
    # logarithm stays an ordinary recipe, so it still merges with any other
    # logarithm of the same value.
    between = _port_recipes(law)
    @test [r.cost for r in between if r.from === coordinate && r.to === parameter &&
        r.operation === exp] == [3.0]
    @test minimum(r.cost for r in between if r.from === parameter && r.to === coordinate) == 1
end

@testset "a log scale alone keeps its tails" begin
    # At a log scale of ±800 the scale itself is 0 or Inf: a converted scale
    # would give `-Inf` and `NaN` where the densities are finite.
    x = [1e-300, 0.0, 1.0, 1e300]
    c = [-800.0, -800.0, 800.0, 800.0]
    reference = setprecision(BigFloat, 1024) do
        [Float64(-big(l) - big(v) * exp(-big(l))) for (v, l) in zip(x, c)]
    end
    tail = _prepared(:exponential, :scale, :coordinate)(x, ones(4), c)
    @test tail ≈ reference rtol=1e-14
    @test all(isfinite, tail)
    # A Normal observation at its location keeps the normalizer alone.
    at_location = _prepared(:normal, :scale, :coordinate)(fill(0.3, 2), ones(2), [-800.0, 800.0])
    @test at_location ≈ [-0.5 * log(2π) + 800.0, -0.5 * log(2π) - 800.0] rtol=1e-14
end

@testset "Gamma log-rate tail densities" begin
    linked = _prepared(:gamma, :rate, :coordinate)
    # The function is the formula, also where the rate times the observation
    # is finite though the rate is not; the cell's shape is the fixture's.
    formula(x, shape, log_rate) = setprecision(BigFloat, 1024) do
        lx = log(big(x))
        Float64(shape * (log_rate + lx) - lx - Laws.loggamma(shape) - exp(log_rate + lx))
    end
    _same(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-12)
    cell_shape = SETTINGS[:gamma][1].shape
    for (x, shape, log_rate) in ((0.5, 2.0, 800.0), (1e-300, 2.5, 1000.0),
                                 (3.0, 0.5, -800.0), (5e-324, 2.0, 720.0))
        @test _same(Laws._gamma_beyond_logpdf(x, shape, log_rate, Laws.loggamma(shape)),
                    formula(x, shape, log_rate))
        @test _same(only(linked([x], [1.0], [log_rate])), formula(x, cell_shape, log_rate))
    end
end

@testset "gamma's formula for a rate beyond the floats states its partials" begin
    partials(x, shape, log_rate) = setprecision(BigFloat, 1024) do
        lx = log(big(x))
        product = exp(log_rate + lx)
        (Float64((shape - 1 - product) / x), Float64(log_rate + lx),
         Float64(shape - product), -1.0)
    end
    _same(a, b) = isequal(a, b) || isapprox(a, b; rtol = 1e-12)
    rule = Laws._gamma_beyond_logpdf
    for (x, shape, log_rate) in ((0.5, 2.0, 0.3), (1e-300, 2.5, 690.0), (1e300, 0.5, -720.0),
                                 (5e-324, 1.0, 710.0), (1e-300, 1.0, 710.0),
                                 (5e-324, 2.0, 720.0), (1e-310, 1.0 + 1e-3, 700.0))
        cut = RK.derivative_cut(rule, (true, true, true, true), x, shape, log_rate,
            Laws.loggamma(shape))
        @test first(cut) == rule(x, shape, log_rate, Laws.loggamma(shape))
        @test all(map(_same, Base.tail(cut), partials(x, shape, log_rate)))
    end
    @test RK.derivative_cut(rule, (true, false, false, false), 5e-324, 1.0, 710.0, 0.0)[2] == -Inf
end

@testset "every endpoint from a log coordinate alone converts nothing it need not" begin
    # A law's density endpoints (a LogNormal has three: the density, its
    # kernel and its normalizer) plan from the log coordinate without `exp` of
    # it. The model generator asks for the kernel and the normalizer.
    for (name, parameter, coordinate) in CLASS
        law = getfield(Laws, name)
        others = Tuple(key for key in keys(SETTINGS[name][1]))
        for endpoint in (:logpdf, :logkernel, :lognormalizer)
            hasproperty(law, endpoint) || continue
            p = plan(getproperty(law, endpoint); have = (:x, others..., coordinate), want = endpoint)
            @test !_converts(p.recipes)
        end
    end
end

@testset "outside a plate a law given both reads both" begin
    exponential = prepare(extract(Laws.exponential; have = (:scale, :log_scale, :x), want = :logpdf))
    @test exponential(2.0, log(3.0), 1.3) ≈ -log(3.0) - 1.3 / 2.0 rtol=1e-15
    normal = prepare(extract(Laws.normal; have = (:location, :scale, :log_scale, :x), want = :logpdf))
    @test normal(0.3, 2.0, log(3.0), 1.3) ≈ D.logpdf(D.Normal(0.3, 2.0), 1.3) + log(2.0) - log(3.0) rtol=1e-14
end

@testset "the exponential forward law's emission cells read the scales" begin
    emissions = prepare(Laws._exponential_hmm_log_emissions)
    @test _binds(emissions, :scale)
    @test _binds(emissions, :log_scale)

    observed = [0.4 1.1; 2.0 0.3; 0.9 0.8; 1.7 2.2; 0.2 0.6]
    scales = [2.0 0.5; 0.7 1.4]
    expected = [sum(D.logpdf(D.Exponential(scales[k, s]), observed[t, s]) for s in 1:2)
        for t in 1:5, k in 1:2]
    @test emissions(observed, scales, 2) ≈ expected rtol=1e-14
end

end
