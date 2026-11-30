# The in-graph partial-centering chart of `jax_source(built, plan; cells)`
# (todo `1ysve2w`): an independent oracle written from public queries only,
# and an adapter that evaluates RKPPL's native charted program. Included by
# test_chart.jl, test_jax_chart.jl and the WarmupHMC suite
# (centering/runtests.jl).
#
# Per cell and element, with `loc` and `ls` the cell's location and log-scale
# at the model point, `t` its `target` and `c` its chart value:
#
#     m = t*loc + exp(t*ls) * (q - c*loc) * exp(-c*ls)
#     log density in the chart = sampler(u) + sum over cells and elements of (t - c)*ls
#
# A scalar `ls` counts once per element of its cell. Unselected coordinates
# pass through; an endpoint never reads its own cell, so the map is
# triangular and the cells' model values follow level by level.

using ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
import Enzyme

const CHART_NOT_IMPLEMENTED = "ReactiveKernelsPPL._chart_program and _chart_query are not " *
    "defined in this checkout: the in-graph chart (todo 1ysve2w) has not landed"

chart_implemented() = isdefined(ReactiveKernelsPPL, :_chart_program) &&
    isdefined(ReactiveKernelsPPL, :_chart_query)

# ── the oracle ──────────────────────────────────────────────────────────────

struct ChartOracle
    # `prepare_query(built, plan, preset)` for the model's `:sampler`, `:prior`,
    # `:likelihood` and `:log_jacobian`.
    sampler::Any
    prior::Any
    likelihood::Any
    log_jacobian::Any
    names::Vector{Symbol}
    ranges::Vector{UnitRange{Int}}
    shapes::Vector{Tuple}
    targets::Vector{Float64}
    # Per cell: a constant `Float64`, or the prepared query of the named value.
    locations::Vector{Any}
    log_scales::Vector{Any}
end

"""
    chart_oracle(built, plan, cells) -> ChartOracle

`cells` in `jax_source`'s chart grammar: `(z = (location, log_scale[, target]),)`,
each endpoint a `Real` or the name of a graph value. The packed positions come
from the binding's own layout (`assign_layout(plan)`), the endpoints from
`prepare_query(built, plan, (name,))`, and the model density from
`prepare_query(built, plan, :sampler)`.
"""
function chart_oracle(built, plan, cells::NamedTuple)
    layout = assign_layout(plan)
    entries = Dict(e.name => e for e in layout.entries)
    queries = Dict{Symbol,Any}()
    endpoint(v::Real) = Float64(v)
    endpoint(v::Symbol) = get!(() -> prepare_query(built, plan, (v,)), queries, v)
    names = collect(Symbol, keys(cells))
    ranges = [entries[n].offset:(entries[n].offset + entries[n].size - 1) for n in names]
    shapes = Tuple[Tuple(entries[n].dims) for n in names]
    targets = [Float64(get(cells[n], :target, 0.0)) for n in names]
    presets = map(p -> prepare_query(built, plan, p), (:sampler, :prior, :likelihood, :log_jacobian))
    ChartOracle(presets..., names, ranges, shapes, targets,
        Any[endpoint(cells[n].location) for n in names],
        Any[endpoint(cells[n].log_scale) for n in names])
end

_oracle_value(e::Float64, u) = e
_oracle_value(e, u) = Base.invokelatest(e, u)
# One value per element of the cell, in Julia's linear order.
_oracle_elements(x::Real, n) = fill(Float64(x), n)
function _oracle_elements(x::AbstractArray{<:Real}, n)
    length(x) == n || error("an endpoint of $(size(x)) for a cell of $n elements")
    collect(Float64, vec(x))
end

"""
    oracle_chart(o, q, chart) -> (; u, endpoints, jacobian, log_density, log_prior,
                                    log_likelihood, log_jacobian)

The model point `u` of chart coordinates `q` at chart values `chart` (a
NamedTuple or Dict by cell name, each value a number or an array of the
cell's shape, one chart value per element), the endpoints there (by cell, as
the graph values are: a scalar or a latent-shaped array), the chart term
`jacobian = sum((t - c) * ls)`, and in the chart: the log density, the
model's log prior and log likelihood at `u`, and the model's log Jacobian plus
the chart term.

The cells are mapped by Jacobi sweeps: each sweep evaluates every endpoint at
the current point, then maps every cell. A cell whose endpoints read cells of
levels below `k` is exact after `k` sweeps, so the sweeps reach a fixed point
(bit for bit) within one sweep more than the number of cells; reaching none
means the endpoints are not triangular, and the oracle throws.
"""
function oracle_chart(o::ChartOracle, q::AbstractVector{<:Real}, chart)
    q = collect(Float64, q)
    # One chart value per element of each cell, in Julia's linear order.
    cs = [_oracle_elements(_chart_field(chart, n), length(r)) for (n, r) in zip(o.names, o.ranges)]
    u = copy(q)
    endpoints_at(x) = [(location = _oracle_value(o.locations[k], x),
                        log_scale = _oracle_value(o.log_scales[k], x)) for k in eachindex(o.names)]
    converged = false
    for _ in 1:(length(o.names) + 1)
        ends = endpoints_at(u)
        next = copy(u)
        for k in eachindex(o.names)
            r, t, c = o.ranges[k], o.targets[k], cs[k]
            loc = _oracle_elements(ends[k].location, length(r))
            ls = _oracle_elements(ends[k].log_scale, length(r))
            next[r] .= t .* loc .+ exp.(t .* ls) .* (q[r] .- c .* loc) .* exp.(-c .* ls)
        end
        converged = next == u
        u = next
        converged && break
    end
    converged || error("the chart oracle reached no fixed point: the cells' endpoints " *
        "are not triangular")
    ends = endpoints_at(u)
    jacobian = sum(sum((o.targets[k] .- cs[k]) .* _oracle_elements(ends[k].log_scale,
        length(o.ranges[k]))) for k in eachindex(o.names); init = 0.0)
    at(query) = Base.invokelatest(query, u)
    (; u, endpoints = NamedTuple{Tuple(o.names)}(Tuple(ends)), jacobian,
       log_density = at(o.sampler) + jacobian, log_prior = at(o.prior),
       log_likelihood = at(o.likelihood), log_jacobian = at(o.log_jacobian) + jacobian)
end

oracle_density(o::ChartOracle, chart) = q -> oracle_chart(o, q, chart).log_density

# Central finite differences, as the WarmupHMC suite takes them.
function chart_fd_gradient(f, x; h = 1e-5)
    [(f(x .+ h .* (eachindex(x) .== j)) - f(x .- h .* (eachindex(x) .== j))) / (2h)
     for j in eachindex(x)]
end

# Relative difference of two gradients, each entry scaled by max(1, |reference|).
chart_gradient_error(g, reference) =
    maximum(abs.(g .- reference) ./ max.(1, abs.(reference)); init = 0.0)

# ── the native charted program (the contract's internal interface) ───────

"""
    native_chart(built, plan, cells; u0 = nothing) -> NamedTuple

RKPPL's native charted program through the contract's internal interface:
`ReactiveKernelsPPL._chart_program(built, plan, cells; u0, on_error)` returns
`(; spec, have, chart_type, wants, cells, layout)`, and
`ReactiveKernelsPPL._chart_query(prog, plan, want)` a prepared callable of
`(q, chart)`, `chart` a NamedTuple with one `Float64` per cell. The result
holds the program's fields and `kernels`, one prepared callable per module
function.
"""
function native_chart(built, plan, cells::NamedTuple; u0 = nothing)
    chart_implemented() || error(CHART_NOT_IMPLEMENTED)
    prog = Base.invokelatest(ReactiveKernelsPPL._chart_program, built, plan, cells;
        u0, on_error = nothing)
    query(want) = Base.invokelatest(ReactiveKernelsPPL._chart_query, prog, plan, want)
    w = prog.wants
    kernels = (log_density = query(w.log_density),
        log_prior = query(get(w, :log_prior, :prior)),
        log_likelihood = query(get(w, :log_likelihood, :likelihood)),
        log_jacobian = query(w.log_jacobian), to_model = query(w.to_model),
        endpoints = query(w.endpoints))
    (; prog..., kernels, ad = Ref{Any}(nothing))
end

"""
    native_chart_value(n, name, q, chart)

Evaluate the native charted program's function `name` (`:log_density`,
`:log_prior`, `:log_likelihood`, `:log_jacobian`, `:to_model` or `:endpoints`)
at chart coordinates `q` and chart values `chart` (a NamedTuple or Dict by
cell name).
"""
native_chart_value(n, name::Symbol, q, chart) =
    Base.invokelatest(n.kernels[name], collect(Float64, q), chart_argument(n, chart))

chart_argument(n, chart) = (names = fieldnames(n.chart_type);
    n.chart_type(Tuple(Float64(chart[k]) for k in names)))

"""
    native_chart_gradient(n, q, chart) -> (value, gradient)

The native charted log density and its gradient in `q` by RK's ordinary
reverse path (`prepare_ad` with native Enzyme), the chart a constant argument.
The first call prepares the gradient, and every chart value reuses it.
"""
function native_chart_gradient(n, q, chart)
    x = collect(Float64, q)
    c = chart_argument(n, chart)
    if n.ad[] === nothing
        n.ad[] = Base.invokelatest(ReactiveKernels.prepare_ad, n.kernels.log_density,
            AutoEnzyme(; mode = Enzyme.Reverse), x, c; active = :unconstrained)
    end
    Base.invokelatest(ReactiveKernels.ad_value_and_gradient, n.ad[], x, c)
end

# The native `endpoints` of one cell, as a NamedTuple or Dict by cell name
# holding `location` and `log_scale`.
_chart_field(x::NamedTuple, k::Symbol) = getfield(x, k)
_chart_field(x::AbstractDict, k::Symbol) = haskey(x, k) ? x[k] : x[String(k)]
native_endpoint(ends, cell::Symbol, role::Symbol) = _chart_field(_chart_field(ends, cell), role)
