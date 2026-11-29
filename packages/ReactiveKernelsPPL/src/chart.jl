# A model's partial centering as a runtime input of its program (todo
# `0xk9s0q`). The cells of `adaptive_centering_problem` select whole
# identity-transformed real latents with a location and a log-scale. Here the
# chart is in the graph: the packed coordinates of a selected latent are its
# chart coordinates `q`, and the latent's model value is
#
#     m = t·loc + exp((t − c)·ls)·(q − c·loc),
#
# with the cell's authored target `t` (the model's own centering) and its
# chart `c`, a runtime input. The density gains the log Jacobian
# `Σ (t − c)·ls` over the cell's elements. At `c = t`, `q = m`. A location or
# log-scale reads the model values of the latents it depends on, including
# those of lower-level cells, so the map is triangular and the endpoint work is
# shared by the chart, its Jacobian and the model's own terms.
#
# The program is the model's generated kernel with each selected latent's
# packed read renamed to `_ppl_chart_q_<name>` and the latent made an input,
# composed with a generated chart fragment that computes the latent, the chart
# log Jacobian and density, the packed model coordinates and the endpoints.

const _CHART_PORT = :_ppl_chart
const _CHART_POSTERIOR = :_ppl_chart_posterior
const _CHART_LOG_JACOBIAN = :_ppl_chart_log_jacobian
const _CHART_MODEL = :_ppl_chart_model
const _CHART_FROM_MODEL = :_ppl_chart_from_model

_chart_q_name(x::Symbol) = Symbol(:_ppl_chart_q_, x)
_chart_endpoint_name(x::Symbol, role::Symbol) = Symbol(:_ppl_chart_, role, :_, x)

# One cell's chart value. A Python caller passes the chart as a dict by cell
# name; the JAX translation (`jax.jl`) reads it by name, or by position from
# RK's tuple form of a named tuple.
_chart_value(chart::NamedTuple, name::Symbol) = getfield(chart, name)

# The value an endpoint family denotes in the fragment: a graph value by name,
# or a numeric constant as a literal of the program.
_chart_endpoint_expr(family) = family isa Symbol ? family : Float64(family)

function _chart_program(built, plan::StructuralPlan, cells::NamedTuple;
        u0 = nothing, on_error = nothing)
    for (name, cell) in pairs(cells)
        cell isa NamedTuple && haskey(cell, :source) && throw(ContractValidationError(
            "[chart] `$name.source`: a charted program takes its chart as a runtime " *
            "argument; give only `location`, `log_scale` and `target`"))
    end
    isempty(cells) && throw(ContractValidationError(
        "[chart] `cells` names no latent; omit it for the model-coordinate program"))
    r = _centering_records(built, plan, cells; u0, on_error)
    built = r.built
    isempty(_centering_chain_names(built.spec)) || throw(ContractValidationError(
        "[chart] a model with `markov_chains` marks has no charted program yet; " *
        "chart its cells without the marks"))
    layout = built.layout
    entries = r.entries
    def = _kernel_expr(plan, layout; validated = true)
    def = _chart_model_def(def, r.records)
    names = Tuple(rec.name for rec in r.records)
    chart_type = NamedTuple{names,NTuple{length(names),Float64}}
    model = _register_packed_check!(_eval_kernel_def(def), layout)
    fragment = _eval_kernel_def(_chart_fragment_def(model, entries, r.records,
        r.kernel_names, chart_type))
    spec = ReactiveKernels.compose(model, fragment)
    base = _query_have(plan)
    at = findlast(n -> n === :unconstrained || n === :_ppl_discrete, base)
    have = (base[1:at]..., _CHART_PORT, base[at+1:end]...)
    endpoints = NamedTuple{names}(Tuple(
        (location = _chart_endpoint_name(n, :location),
         log_scale = _chart_endpoint_name(n, :log_scale)) for n in names))
    single = all(rec -> rec.stage == 1, r.records)
    wants = (log_density = _CHART_POSTERIOR, log_prior = workflow_wants(:prior),
             log_likelihood = workflow_wants(:likelihood),
             log_jacobian = _CHART_LOG_JACOBIAN, to_model = _CHART_MODEL, endpoints,
             from_model = single ? _CHART_FROM_MODEL : nothing)
    records = [(; rec.name, rec.offset, rec.size, rec.target, level = rec.stage,
                rec.scalar_location, rec.scalar_log_scale) for rec in r.records]
    (; spec, have, chart_type, wants, cells = records, layout)
end

# The model's kernel definition with each selected latent's packed read
# assigned to `_ppl_chart_q_<name>` and the latent taken as an input, so the
# chart fragment's value of it is what every statement reads.
function _chart_model_def(def::Expr, records)
    Meta.isexpr(def, :(=), 2) || throw(ArgumentError("[chart] unexpected kernel definition"))
    signature, body = def.args
    body = copy(body)
    args = copy(signature.args)
    for rec in records
        found = 0
        for (i, ex) in enumerate(body.args)
            Meta.isexpr(ex, :(=), 2) || continue
            lhs = ex.args[1]
            sym, type = Meta.isexpr(lhs, :(::), 2) ? (lhs.args[1], lhs.args[2]) : (lhs, nothing)
            sym === rec.name || continue
            found += 1
            q = _chart_q_name(rec.name)
            body.args[i] = Expr(:(=), type === nothing ? q : :($q::$type), ex.args[2])
            push!(args, type === nothing ? rec.name : :($(rec.name)::$type))
        end
        found == 1 || throw(ContractValidationError(
            "[chart] `$(rec.name)`: expected one packed read of the latent in the " *
            "generated program, found $found"))
    end
    Expr(:(=), Expr(:call, args...), body)
end

# The chart fragment: inputs are the latents' chart coordinates, the chart,
# the endpoints and the model's density and Jacobian; outputs are the latents'
# model values, the chart log Jacobian and density, the packed model
# coordinates and one location and log-scale port per cell.
function _chart_fragment_def(model, entries, records, kernel_names, chart_type)
    port_type(n) = ReactiveKernels.valtype(model.ports[n])
    inputs = Dict{Symbol,Any}()
    use(n::Symbol) = (inputs[n] = port_type(n); n)
    use(x) = x
    stmts = Expr[]
    terms = Any[]
    for rec in records
        x = rec.name
        q = use(_chart_q_name(x))
        c = Symbol(:_ppl_chart_c_, x)
        push!(stmts, :($c = $(GlobalRef(@__MODULE__, :_chart_value))($(_CHART_PORT), $(QuoteNode(x)))))
        loc = use(_chart_endpoint_expr(kernel_names[rec.location]))
        ls = use(_chart_endpoint_expr(kernel_names[rec.log_scale]))
        t = Float64(rec.target)
        lname, sname = _chart_endpoint_name(x, :location), _chart_endpoint_name(x, :log_scale)
        push!(stmts, :($lname = $loc), :($sname = $ls))
        d = Symbol(:_ppl_chart_d_, x)
        push!(stmts, :($d = ($t - $c) .* $sname))
        shifted = :($q .- $c .* $lname)
        value = t == 0 ? :($shifted .* exp.($d)) :
            t == 1 ? :($lname .+ $shifted .* exp.($d)) :
            :($t .* $lname .+ $shifted .* exp.($d))
        push!(stmts, :($x::$(port_type(x)) = $value))
        # `from_model`: read as model coordinates, the packed slice is the
        # model value, and its chart coordinates follow from the same
        # endpoints when they read no other charted latent (level 1).
        if rec.stage == 1
            unshifted = t == 0 ? q : :($q .- $t .* $lname)
            push!(stmts, :($(Symbol(:_ppl_chart_from_, x)) =
                $c .* $lname .+ $unshifted .* exp.(.-$d)))
        end
        # A scalar log-scale counts once per element of the latent.
        push!(terms, :(sum($d .+ zero.($q))))
    end
    use(:posterior); use(:log_jacobian); use(:unconstrained)
    term = length(terms) == 1 ? only(terms) : Expr(:call, :+, terms...)
    push!(stmts, :(_ppl_chart_term = $term),
        :($(_CHART_LOG_JACOBIAN)::Float64 = log_jacobian + _ppl_chart_term),
        :($(_CHART_POSTERIOR)::Float64 = posterior + _ppl_chart_term))
    # The packed model coordinates: the chart coordinates with each selected
    # latent's range holding its model value, in packed order.
    pieces = Any[]
    back = Any[]
    stop = :0
    for rec in sort(collect(records); by = rec -> rec.offset)
        e = entries[rec.name]
        range = _entry_range(e)
        for s in _expr_symbols(range)
            haskey(model.ports, s) && use(s)
        end
        lo, hi = Symbol(:_ppl_chart_lo_, rec.name), Symbol(:_ppl_chart_hi_, rec.name)
        push!(stmts, :($lo = first($range)), :($hi = last($range)))
        push!(pieces, :(view(unconstrained, ($stop + 1):($lo - 1))), :(vec($(rec.name))))
        push!(back, :(view(unconstrained, ($stop + 1):($lo - 1))),
            :(vec($(Symbol(:_ppl_chart_from_, rec.name)))))
        stop = hi
    end
    push!(pieces, :(view(unconstrained, ($stop + 1):length(unconstrained))))
    push!(back, :(view(unconstrained, ($stop + 1):length(unconstrained))))
    push!(stmts, :($(_CHART_MODEL)::Vector{Float64} = vcat($(pieces...))))
    all(rec -> rec.stage == 1, records) &&
        push!(stmts, :($(_CHART_FROM_MODEL)::Vector{Float64} = vcat($(back...))))
    push!(stmts, :(return $(_CHART_POSTERIOR)))
    args = Any[:($(_CHART_PORT)::$chart_type)]
    for n in sort!(collect(keys(inputs)))
        push!(args, :($n::$(inputs[n])))
    end
    Expr(:(=), Expr(:call, :_ppl_chart_fragment, args...), Expr(:block, stmts...))
end

function _expr_symbols(ex, out = Set{Symbol}())
    ex isa Symbol && push!(out, ex)
    ex isa Expr && foreach(a -> _expr_symbols(a, out), ex.args)
    out
end

# A native preparation of one charted output, called with the chart
# coordinates and the chart, `(q, chart)`, over the plan's bound data.
function _chart_query(prog, plan::StructuralPlan, want; on_error = nothing)
    spec = prog.spec
    wantv = want isa NamedTuple ?
        map(w -> w isa NamedTuple ? map(n -> spec[n], w) : spec[w], want) : spec[want]
    Base.invokelatest(_prepare_cached, plan, spec; have = prog.have,
        want = wantv, bound = _query_bound(plan), on_error)
end
