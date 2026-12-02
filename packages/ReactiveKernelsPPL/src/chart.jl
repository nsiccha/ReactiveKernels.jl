# A model's partial centering as a runtime input of its program (todo
# `0xk9s0q`). The cells of `adaptive_centering_problem` select whole
# latents with a location and a log-scale on their packed scale. Here the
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
    names = Tuple(rec.name for rec in r.records)
    # No reader of a charted latent may read its packed coordinates, which
    # are chart coordinates here: affine coefficients and grouped priors
    # read the named model value instead of a coordinate view.
    def = _with_unviewed_coordinates(names) do
        _kernel_expr(plan, layout; validated = true)
    end
    def, flats = _chart_model_def(def, r.records, entries)
    chart_type = NamedTuple{names,NTuple{length(names),Float64}}
    model = _register_packed_check!(_eval_kernel_def(def), layout)
    fragment = _eval_kernel_def(_chart_fragment_def(model, entries, r.records,
        r.kernel_names, chart_type, flats))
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
# chart fragment's value of it is what every statement reads. A matrix latent
# is read in two steps, its flat column-major block
# (`_ppl_arrflat_<name> = view(unconstrained, …)`, which its prior reads)
# and `<name> = reshape(_ppl_arrflat_<name>, …)`: both are renamed, and both
# become inputs, the flat block being `vec` of the latent's model value.
# Returns the definition and, per latent, its flat block's name or `nothing`.
function _chart_model_def(def::Expr, records, entries)
    Meta.isexpr(def, :(=), 2) || throw(ArgumentError("[chart] unexpected kernel definition"))
    signature, body = def.args
    body = copy(body)
    args = copy(signature.args)
    flats = Dict{Symbol,Union{Symbol,Nothing}}()
    roots = Set{Int}()
    # Rename the one statement assigning `name` to `to` (with `rhs`
    # replaced), take `name` as an input of its declared type, and return
    # the statement's position and right-hand side.
    function rename!(name, to; rhs = identity)
        at = [i for (i, ex) in enumerate(body.args) if Meta.isexpr(ex, :(=), 2) &&
              _chart_lhs(ex.args[1])[1] === name]
        length(at) == 1 || throw(ContractValidationError(
            "[chart] `$name`: expected one packed read of the latent in the " *
            "generated program, found $(length(at))"))
        i = only(at)
        sym, type = _chart_lhs(body.args[i].args[1])
        value = rhs(body.args[i].args[2])
        body.args[i] = Expr(:(=), type === nothing ? to : :($to::$type), value)
        push!(args, type === nothing ? name : :($name::$type))
        push!(roots, i)
        i, value
    end
    for rec in records
        x = rec.name
        if entries[x].transform !== :identity
            # A transformed latent is charted in its packed coordinates: every
            # read of its packed slice (its constrain, Jacobian and prior) reads
            # the slice's model value instead, which the fragment computes.
            _chart_transformed_reads!(body, entries, x)
            push!(args, :($(_chart_m_name(x))::$(_chart_packed_type(entries[x]))))
            flats[x] = nothing
            continue
        end
        flat = Symbol(:_ppl_arrflat_, x)
        qflat = Symbol(:_ppl_chart_qflat_, x)
        _, value = rename!(x, _chart_q_name(x);
            rhs = v -> _chart_reads_flat(v, flat) ? _chart_substitute(v, flat => qflat) : v)
        if _chart_reads_flat(value, qflat)
            rename!(flat, qflat)
            flats[x] = flat
        else
            flats[x] = nothing
        end
    end
    # The charted reads, found by name: a transformed latent's inserted read
    # moves the statements after it.
    qnames = Set{Symbol}()
    for rec in records
        push!(qnames, _chart_q_name(rec.name), Symbol(:_ppl_chart_qflat_, rec.name))
    end
    roots = Set(i for (i, ex) in enumerate(body.args)
                if Meta.isexpr(ex, :(=), 2) && _chart_lhs(ex.args[1])[1] in qnames)
    _chart_check_packed_reads(body, roots, records, entries)
    Expr(:(=), Expr(:call, args...), body), flats
end

_chart_lhs(lhs) = Meta.isexpr(lhs, :(::), 2) ? (lhs.args[1], lhs.args[2]) : (lhs, nothing)

# The packed model coordinates of a transformed charted latent.
_chart_m_name(x::Symbol) = Symbol(:_ppl_chart_m_, x)
_chart_packed_type(e) = isempty(e.dims) && e.size == 1 ? Float64 : AbstractVector{Float64}

# A read of the packed vector (`view(unconstrained, i)`, `unconstrained[i]`).
function _chart_packed_read(ex)
    ex isa Expr || return nothing
    f = ex.head === :call && !isempty(ex.args) ? ex.args[1] : nothing
    if f !== nothing && (f === :view || f == :(Base.view) ||
            (f isa GlobalRef && f.name === :view)) &&
            length(ex.args) == 3 && ex.args[2] === :unconstrained
        return ex.args[3]
    elseif ex.head === :ref && length(ex.args) == 2 && ex.args[1] === :unconstrained
        return ex.args[2]
    end
    nothing
end

# Replace every read of the transformed latent `x`'s packed slice in `body` by
# its model value `_ppl_chart_m_<x>`, and assign the slice itself, the chart
# coordinates, to `_ppl_chart_q_<x>` before the first such read. Returns the
# position of that assignment. A read of part of the slice is refused: it
# would see chart coordinates.
function _chart_transformed_reads!(body, entries, x)
    e = entries[x]
    slice = e.offset:(e.offset + e.size - 1)
    positions = _chart_position_values(entries)
    m = _chart_m_name(x)
    first_read = Ref{Any}(nothing)
    function swap(ex)
        index = _chart_packed_read(ex)
        if index !== nothing
            at = _chart_index_value(index, positions)
            hit = at === nothing || !isempty(intersect(at, slice))
            hit || return ex
            at !== nothing && (at isa Int ? (e.size == 1 && at == e.offset) : collect(at) == collect(slice)) ||
                throw(ContractValidationError("[chart] the generated program reads part of " *
                    "`$x`'s packed coordinates (`$(sprint(show, ex))`); a transformed latent " *
                    "is charted only where every reader reads its whole slice"))
            first_read[] === nothing && (first_read[] = ex)
            return m
        end
        ex isa Expr ? Expr(ex.head, (swap(a) for a in ex.args)...) : ex
    end
    at = nothing
    for (i, st) in enumerate(body.args)
        new = swap(st)
        new == st && continue
        body.args[i] = new
        at === nothing && (at = i)
    end
    at === nothing && throw(ContractValidationError(
        "[chart] `$x`: the generated program does not read its packed coordinates"))
    insert!(body.args, at, :($(_chart_q_name(x))::$(_chart_packed_type(e)) = $(first_read[])))
    at
end

# `reshape(<flat>, dims...)`: a matrix latent's read of its flat block.
_chart_reads_flat(v, flat::Symbol) = Meta.isexpr(v, :call) && length(v.args) >= 2 &&
    v.args[1] === :reshape && v.args[2] === flat

_chart_substitute(ex::Symbol, (from, to)::Pair) = ex === from ? to : ex
_chart_substitute(ex::Expr, p::Pair) = Expr(ex.head, (_chart_substitute(a, p) for a in ex.args)...)
_chart_substitute(ex, ::Pair) = ex

# Every read of the packed vector at an index (`view(unconstrained, i)`,
# `unconstrained[i]`) in `ex`.
function _chart_packed_indices!(out, ex)
    ex isa Expr || return out
    f = ex.head === :call && !isempty(ex.args) ? ex.args[1] : nothing
    if f !== nothing && (f === :view || f == :(Base.view) ||
            (f isa GlobalRef && f.name === :view)) &&
            length(ex.args) == 3 && ex.args[2] === :unconstrained
        push!(out, ex.args[3])
    elseif ex.head === :ref && length(ex.args) == 2 && ex.args[1] === :unconstrained
        push!(out, ex.args[2])
    end
    foreach(a -> _chart_packed_indices!(out, a), ex.args)
    out
end

# The positions an index denotes in this binding (`k`, `a:b`, `a:s:b`, with
# integer arithmetic over literals and the layout's position names, whose
# values `values` holds), or `nothing` when it is not such an expression.
_chart_index_value(i::Integer, values) = Int(i)
_chart_index_value(i::Symbol, values) = get(values, i, nothing)
function _chart_index_value(i::Expr, values)
    Meta.isexpr(i, :call) && i.args[1] in (:+, :-, :*, :(:)) || return nothing
    args = [_chart_index_value(a, values) for a in i.args[2:end]]
    all(a -> a isa Int, args) || return nothing
    f = i.args[1]
    f === :(:) ? (length(args) == 2 ? (args[1]:args[2]) :
                  length(args) == 3 ? (args[1]:args[2]:args[3]) : nothing) :
        f === :+ ? sum(args) : f === :* ? prod(args) :
        length(args) == 1 ? -args[1] : length(args) == 2 ? args[1] - args[2] : nothing
end
_chart_index_value(i, values) = nothing

# The value of each position name of the layout in this binding: an entry's
# first and last packed positions (`e.positions`, a computed size's
# `_ppl_last_z`), from its offset and size.
function _chart_position_values(entries)
    out = Dict{Symbol,Int}()
    for e in values(entries)
        e.positions === nothing && continue
        lo, hi = e.positions
        lo isa Symbol && (out[lo] = e.offset)
        hi isa Symbol && (out[hi] = e.offset + e.size - 1)
    end
    out
end

# A charted latent's coordinates are chart coordinates, so a statement other
# than its own read that reads them would see the chart, not the model: refuse
# such a program instead of computing it. Each read's positions in this
# binding are compared with the charted latents'; a read at an index this
# cannot evaluate is refused too, since nothing shows it misses them.
function _chart_check_packed_reads(body, roots, records, entries)
    charted = Dict(rec.name => entries[rec.name] for rec in records)
    numeric = Dict(n => e.offset:(e.offset + e.size - 1) for (n, e) in charted)
    positions = _chart_position_values(entries)
    for (i, ex) in enumerate(body.args)
        i in roots && continue
        for index in _chart_packed_indices!(Any[], ex)
            at = _chart_index_value(index, positions)
            hit = at === nothing ? :unknown :
                findfirst(r -> !isempty(intersect(r, at)), numeric)
            hit === nothing && continue
            what = hit === :unknown ? "a charted latent" : "`$hit`"
            throw(ContractValidationError(
                "[chart] the generated program reads the packed coordinates of " *
                "$what directly (`$(sprint(show, ex))`), where they are chart " *
                "coordinates; this model has no charted program yet"))
        end
    end
end

# The chart fragment: inputs are the latents' chart coordinates, the chart,
# the endpoints and the model's density and Jacobian; outputs are the latents'
# model values, the chart log Jacobian and density, the packed model
# coordinates and one location and log-scale port per cell. A matrix latent's
# flat block (`flats`) is `vec` of its model value.
function _chart_fragment_def(model, entries, records, kernel_names, chart_type, flats)
    port_type(n) = ReactiveKernels.valtype(model.ports[n])
    # One packed piece of a latent's value: a scalar as it is, an array by
    # `vec` in column-major order.
    packed(x, value) = port_type(x) <: Real ? value : :(vec($value))
    inputs = Dict{Symbol,Any}()
    use(n::Symbol) = (inputs[n] = port_type(n); n)
    use(x) = x
    stmts = Expr[]
    terms = Any[]
    for rec in records
        x = rec.name
        q = use(_chart_q_name(x))
        # A transformed latent's fragment value is its packed model value.
        transformed = entries[x].transform !== :identity
        mx = transformed ? _chart_m_name(x) : x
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
        push!(stmts, :($mx::$(port_type(mx)) = $value))
        flat = flats[x]
        flat === nothing || push!(stmts, :($flat::$(port_type(flat)) = vec($x)))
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
        # The latent's first and last packed positions as the layout states
        # them: literals, or the layout's position names (data-derived sizes).
        # Written out rather than as `first(a:b)`, which jax_source would not
        # keep a static integer for a literal range.
        first_at, last_at = e.positions === nothing ?
            (e.offset, e.offset + e.size - 1) : e.positions
        for s in union(_expr_symbols(first_at), _expr_symbols(last_at))
            haskey(model.ports, s) && use(s)
        end
        lo, hi = Symbol(:_ppl_chart_lo_, rec.name), Symbol(:_ppl_chart_hi_, rec.name)
        push!(stmts, :($lo = $first_at), :($hi = $last_at))
        mx = entries[rec.name].transform === :identity ? rec.name : _chart_m_name(rec.name)
        push!(pieces, :(view(unconstrained, ($stop + 1):($lo - 1))), packed(mx, mx))
        push!(back, :(view(unconstrained, ($stop + 1):($lo - 1))),
            packed(rec.name, Symbol(:_ppl_chart_from_, rec.name)))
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
