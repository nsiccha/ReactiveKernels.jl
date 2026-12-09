# ── Posterior-predictive draws ─────────────────────────────────────────
#
# The graph computes, for every observation, the arguments of the law it is
# drawn from: a value of the parameters and the design like any other, with
# no randomness in it. The draw happens at the query boundary, in ordinary
# Julia: the Distributions.jl extension builds each observation's law from
# those arguments and `rand(rng, law)` draws it (user decision
# `ReactiveKernels:snag.predictive-rng-f-f51c6561/decisions/2026-10-21T10-08-19-848-05ameuz`,
# option 1; generation may reuse Distributions.jl, principle `0vu7yfd`).
# No RNG enters an RK kernel, and the sampler's coordinates, density and
# gradients are untouched: the law node is a separate WANT.

_law_name(label::Symbol) = Symbol(:_ppl_law_, label)

_is_logpdf_call(ex) = Meta.isexpr(ex, :call) && ex.args[1] isa Expr &&
    ex.args[1].head === :. && ex.args[1].args[2] == QuoteNode(:logpdf)
_has_logpdf_call(ex) = ex isa Expr && ex.head !== :(->) &&
    (_is_logpdf_call(ex) || any(_has_logpdf_call, ex.args))
_is_minus_infinity(ex) = ex == -Inf || ex == :(-Inf)

# The RK distribution object whose `logpdf` IS the cell's density at the
# response `y`, or `nothing`. The density may sit inside support guards
# (`cond ? density : -Inf`), the clamp law's tail arms (`y <= lo ?
# log(cdf(lo)) : density`) and, for truncation, minus the log mass inside the
# bounds: the evidence algebra of `evidence.jl`. A density that computes
# anything else with the object's `logpdf` (a hurdle, a mixture, a weight)
# has no such object, so it is not drawn from one.
function _endpoint_density(ex, y::Symbol, kind::Symbol)
    ex isa Expr || return nothing
    if Meta.isexpr(ex, :block)
        body = filter(a -> !(a isa LineNumberNode), ex.args)
        length(body) == 1 || return nothing
        return _endpoint_density(only(body), y, kind)
    elseif _is_logpdf_call(ex)
        length(ex.args) == 2 && y in _statement_value_reads!(Set{Symbol}(), ex.args[2]) ||
            return nothing
        return ex.args[1].args[1]
    elseif Meta.isexpr(ex, :if, 3)
        a, b = ex.args[2], ex.args[3]
        # One arm is the density; the other ends the cell without it (an
        # impossible observation, or a censored tail's mass).
        terminal(arm) = _is_minus_infinity(arm) || arm == 0.0 || !_has_logpdf_call(arm)
        terminal(b) && return _endpoint_density(a, y, kind)
        terminal(a) && return _endpoint_density(b, y, kind)
        return nothing
    elseif kind === :truncated && Meta.isexpr(ex, :call, 3) && ex.args[1] === :- &&
            !_has_logpdf_call(ex.args[3])
        return _endpoint_density(ex.args[2], y, kind)
    end
    return nothing
end

# A cell over a converted value (`_with_converted_arm`) states its law twice:
# over the converted value in the arm its test selects, and over the
# link-space input in the other. The test reads a generated converted value
# (`_ppl_cv_…`), as a plate argument or as a statement of the cell, which
# names such a branch. Both arms are one law, so a reader of the cell's law
# takes the link-space arm: it holds wherever the cell does, and it is the
# cell a predictor per row has.
_converted_cell_arguments(params, lanes) = Set{Symbol}(p for (p, lane) in zip(params, lanes)
    if p isa Symbol && _is_converted_name(_cell_argument_name(lane)))
_link_space_arms(ex, converted::Set{Symbol}) = ex
function _link_space_arms(ex::Expr, converted::Set{Symbol})
    isempty(converted) && return ex
    if Meta.isexpr(ex, :if, 3)
        reads = _statement_value_reads!(Set{Symbol}(), ex.args[1])
        any(name -> name in converted || _is_converted_name(name), reads) &&
            return _link_space_arms(ex.args[3], converted)
    end
    return Expr(ex.head, Any[_link_space_arms(a, converted) for a in ex.args]...)
end

# An RK distribution object's construction, as a named tuple of its
# arguments tagged with the object's name: `normal(loc, s)` gives
# `(law = Val{:normal}(), _1 = loc, _2 = s)`, `poisson(; log_rate = eta)`
# gives `(law = Val{:poisson}(), log_rate = eta)`. A value the extension maps
# to a Distributions.jl law.
function _law_fields(X)
    Meta.isexpr(X, :call) || return nothing
    ctor = X.args[1]
    name = ctor isa GlobalRef ? ctor.name : ctor isa Symbol ? ctor : return nothing
    tag = Expr(:call, Expr(:curly, GlobalRef(Base, :Val), QuoteNode(name)))
    fields = Any[Expr(:(=), :law, tag)]
    position = 0
    for a in X.args[2:end]
        if Meta.isexpr(a, :parameters)
            for kw in a.args
                Meta.isexpr(kw, :kw, 2) || return nothing
                push!(fields, Expr(:(=), kw.args[1], kw.args[2]))
            end
        elseif Meta.isexpr(a, :kw, 2)
            push!(fields, Expr(:(=), a.args[1], a.args[2]))
        else
            position += 1
            push!(fields, Expr(:(=), Symbol(:_, position), a))
        end
    end
    return fields
end

# The statements of `stmts` the last one needs, in order, and every name
# they read.
function _needed_statements(stmts::Vector{Expr})
    target = stmts[end]
    needed = _statement_value_reads!(Set{Symbol}(), target.args[2])
    keep = Expr[target]
    for st in reverse(stmts[1:end-1])
        names = _assigned_names(st)
        (isempty(names) || isempty(intersect(names, needed))) && continue
        pushfirst!(keep, st)
        _statement_value_reads!(needed, st.args[2])
    end
    return keep, needed
end

# A response whose observations have no single law to draw from.
_law_refused(r::LikelihoodSpec) = r.weights !== nothing || r.mi_jobs !== nothing ||
    r.family === MixtureFam || r.evidence.kind === :interval_censored

# The law plate of a response, read off its pointwise density plate: the same
# plate without the response's own input, whose cell keeps the cell
# statements the distribution object's arguments need and returns those
# arguments (`_law_fields`), with the evidence bounds. Returns `nothing` when
# the density is not one RK distribution object of the response.
function _law_statement(r::LikelihoodSpec, stmts::Vector{Expr})
    _law_refused(r) && return nothing
    # Predictive adapters identify RK library objects by their name. A caller
    # can author a density with the same name and a different sampling law.
    r.family isa _LocationScaleFamily &&
        r.family.binding.mod !== DistributionKernelSources && return nothing
    pw = _pw_name(r.label)
    i = findlast(st -> Meta.isexpr(st, :(=), 2) && st.args[1] === pw, stmts)
    i === nothing && return nothing
    rhs = stmts[i].args[2]
    _is_plate_do(rhs) || return nothing
    lanes = rhs.args[1].args[2:end]
    lambda = rhs.args[2]
    params = Meta.isexpr(lambda.args[1], :tuple) ? lambda.args[1].args : Any[lambda.args[1]]
    length(params) == length(lanes) || return nothing
    body = Expr[a for a in lambda.args[2].args if !(a isa LineNumberNode)]
    isempty(body) && return nothing
    locals, final = body[1:end-1], body[end]
    response = params[1]
    response isa Symbol || return nothing
    final = _link_space_arms(final, _converted_cell_arguments(params, lanes))
    endpoint = _endpoint_density(final, response, r.evidence.kind)
    endpoint === nothing && return nothing
    fields = _predictive_fields(endpoint)
    fields === nothing && return nothing
    ev = r.evidence
    if ev.kind !== :none
        push!(fields, Expr(:(=), :evidence,
            Expr(:call, Expr(:curly, GlobalRef(Base, :Val), QuoteNode(ev.kind)))))
        for (field, bound) in ((:lower, ev.lower), (:upper, ev.upper))
            bound === nothing && continue
            if bound isa Real
                push!(fields, Expr(:(=), field, Float64(bound)))
            else
                k = findfirst(==(bound), lanes)
                k === nothing && return nothing
                push!(fields, Expr(:(=), field, params[k]))
            end
        end
    end
    value = Expr(:tuple, fields...)
    keep, needed = _needed_statements(Expr[locals..., :(_ppl_law_cell = $value)])
    response in needed && return nothing
    used = [k for k in eachindex(params) if _symbol_in(params[k], needed)]
    cell = Expr(:block, LineNumberNode(0, :generator), keep[1:end-1]..., value)
    # The response's input is gone, and the arguments left may all be numbers
    # shared by every entry. A one-entry anchor keeps the plate batched; the
    # query broadcasts the laws over the response's entries, as Julia does.
    anchor = Symbol(:_ppl_law_anchor_, r.label)
    plate_call = Expr(:do, Expr(:call, :plate, :(fill(false, 1)), lanes[used]...),
        Expr(:(->), Expr(:tuple, anchor, params[used]...), cell))
    return Expr(:(=), _law_name(r.label), plate_call)
end

# A dotted `@plate` cell draws one array per index only when its response
# holds arrays: the bound value, or, for a response the binding leaves
# absent, the value the built program types it as (`_absent_typed_as`).
# A cell whose location is one number per index draws one value per index.
_array_cell_response(plan::StructuralPlan, r::LikelihoodSpec) =
    _cell_broadcast_response(plan, r) && _holds_arrays(get(plan.columns, r.response, nothing))

# The predictive entry of a response: its law plate's cells as columns
# (`_ppl_law_columns`), and the response entries a ranged observation's cells
# belong to.
function _law_entry(r::LikelihoodSpec, plan::StructuralPlan, rs::Vector{Expr})
    name = _law_name(r.label)
    any(st -> _assigned_name(st) === name, rs) || return nothing
    columns = GlobalRef(@__MODULE__, _cell_broadcast_response(plan, r) &&
        !_array_cell_response(plan, r) ? :_ppl_law_value_cells : :_ppl_law_columns)
    response = QuoteNode(r.response)
    indices = Symbol(:_ppl_range_indices_, r.label)
    if r.range isa Expr && !_array_cell_response(plan, r) &&
            any(st -> _assigned_name(st) === indices, rs)
        return :((; $columns($name, $response)..., indices = $indices))
    end
    return :($columns($name, $response))
end

# The law plate returns one record per cell, `(law = Val{:normal}(), _1 = …,
# _2 = …, evidence = Val{:censored}(), lower = …)`. RK batches a value over
# positions (`vectorize`) only when its leaves are numbers or numeric arrays,
# so the predictive node holds those records as columns, one array per
# argument, keyed by the law's and the evidence's names:
# `(law = (normal = (_1 = A, _2 = B),), evidence = (censored = (lower = L,),))`.
# Every column has the law plate's shape. A response holding one array per
# index concatenates its indices' cells, in index order, and records each
# index's plate shape as a column of `sizes`. An empty response has no law.
# `response` names the response in errors.
function _ppl_law_columns(cells::AbstractArray{T}, response::Symbol) where {T<:NamedTuple}
    isconcretetype(T) && return _law_record_columns(cells, T, response)
    return isempty(cells) ? (law = NamedTuple(),) :
        _law_record_columns(cells, typeof(first(cells)), response)
end
function _ppl_law_columns(groups::AbstractVector{<:AbstractArray{<:NamedTuple,N}},
        response::Symbol) where {N}
    sizes = Matrix{Int}(undef, N, length(groups))
    for (i, g) in enumerate(groups)
        sizes[:, i] .= size(g)
    end
    cells = isempty(groups) ? eltype(eltype(groups))[] : reduce(vcat, vec.(groups))
    return (; _ppl_law_columns(cells, response)..., sizes)
end
# The laws of a dotted cell the binding observes as one value per index:
# one law per index, flattened, unless the cell broadcasts its law over
# arrays the binding could not see (an opaque location).
function _ppl_law_value_cells(groups::AbstractVector{<:AbstractArray{T}},
        response::Symbol) where {T<:NamedTuple}
    all(g -> length(g) == 1, groups) || _ppl_law_array_cells(response,
        isempty(groups) ? () : Base.tail(fieldnames(eltype(first(groups)))))
    return _ppl_law_columns(map(only, groups), response)
end
_ppl_law_value_cells(cells, response::Symbol) = _ppl_law_columns(cells, response)

# An empty response, or one whose law plate yields no typed cells.
function _ppl_law_columns(cells::Union{Tuple{},AbstractArray}, response::Symbol)
    isempty(cells) || all(isempty, cells) || throw(ContractValidationError(
        "[query] the observation laws of `$response` are $(typeof(cells)), not " *
        "records of law arguments"))
    return (law = NamedTuple(),)
end

_law_column(cells, ::Val{field}) where {field} = map(c -> getfield(c, field), cells)
# `(name = (field = column, …),)` for a `Val{name}` tag.
_tagged_columns_expr(::Type{Val{name}}, fields::Tuple) where {name} =
    :(NamedTuple{($(QuoteNode(name)),)}((NamedTuple{$fields}(($((
        :(_law_column(cells, Val($(QuoteNode(f))))) for f in fields)...),)),)))
# A law argument that holds an array per cell: the cell broadcasts its law
# over an array per index, but the binding observes one value per index
# because it could not prove the cell's rank (an opaque location; see
# `_computed_cell_rank`). Its laws have no one-number-per-argument layout.
_ppl_law_array_cells(response::Symbol, fields) = throw(ContractValidationError(
    "[query] the observation cells of `$response` broadcast their law over an " *
    "array per index (law arguments $(join(fields, ", ")) hold arrays), but its " *
    "binding observes one value per index: the binding could not prove the " *
    "cells' rank from the model. Declare it when binding the design: " *
    "`bind_data(plan, design; response_cell_ranks = ($response = 1,))` for a " *
    "vector per index, `2` for a matrix"))
# `_law_statement` writes a cell as the law, its arguments, then `evidence`
# and the bounds. The field names are the cell type's, so the columns'
# layout is known when this compiles and the node stays concretely typed.
@generated function _law_record_columns(cells::AbstractArray,
        ::Type{NamedTuple{K,V}}, response::Symbol) where {K,V}
    i = findfirst(==(:evidence), K)
    args, bounds = i === nothing ? (K[2:end], ()) : (K[2:i-1], K[i+1:end])
    arrays = Tuple(f for (f, T) in zip(K, V.parameters)
        if f in args && T <: AbstractArray)
    isempty(arrays) || return :(_ppl_law_array_cells(response, $arrays))
    entry = :(law = $(_tagged_columns_expr(V.parameters[1], args)))
    i === nothing && return :(($entry,))
    return :(($entry, evidence = $(_tagged_columns_expr(V.parameters[i], bounds))))
end

function _predictive_statement(points::Vector{Pair{Symbol,Any}},
        laws::Vector{Pair{Symbol,Any}})
    covered = Set(first.(laws))
    missing = Tuple(name for (name, _) in points if !(name in covered))
    isempty(missing) || return Expr(:(=), :_ppl_predictive, Expr(:call,
        GlobalRef(@__MODULE__, :_ppl_predictive_unsupported),
        Expr(:tuple, QuoteNode.(missing)...)))
    values = isempty(laws) ? :(NamedTuple()) :
        Expr(:tuple, (Expr(:(=), name, value) for (name, value) in laws)...)
    return Expr(:(=), :_ppl_predictive, values)
end

_ppl_predictive_unsupported(names::Tuple) = throw(ContractValidationError(
    "[query] predictive draws cover responses whose density is one RK " *
    "distribution object (Normal, LogNormal, Student t, Gamma, Poisson, " *
    "Binomial, …), plain, censored or truncated, observed through a flat, " *
    "ranged or in-cell plate. This program has no law to draw " *
    join(names, ", ") * " from. Not covered yet: densities that are not one " *
    "such object (mixtures, hurdle models, Beta, …), joint multivariate " *
    "observations (`MvNormal` / `MvNormalCholesky` vectors, in a `@plate` " *
    "cell or whole), caller-owned sampling laws (`LogDensity`), scalar `~` " *
    "observations and conditioned declarations. Weighted, interval-censored " *
    "and packed (`mi`) responses define no single draw"))

# ── Query surface ───────────────────────────────────────────────────────

"""
    PredictiveQuery

A prepared posterior-predictive query (`prepare_predictive`). Call it as
`q(u, rng)` for one draw of every observation at the parameters `u`, or use
[`predictive_draws!`](@ref) and [`predictive_laws`](@ref). Not thread-safe:
prepare one per thread.
"""
struct PredictiveQuery{K,T}
    kernel::K
    targets::T
end

"""
    prepare_predictive(built, plan) -> PredictiveQuery

Prepare posterior-predictive draws of every observation of `plan` on the
graph `built` (`build_kernel` of a binding of the same program). `plan` may
leave its responses absent (a prediction design): the laws read only the
values the observations' distributions receive, and each draw takes the
shape the response would have.

The graph computes each observation's law arguments; drawing happens in
ordinary Julia, so it needs `using Distributions` (the package extension
that builds each law). Every response's family maps to its Distributions.jl
law, with `censored` and `truncated` evidence wrapped as RKPPL observes it
(the clamp law and the renormalized law). Mixtures, weighted,
interval-censored and packed responses, caller-owned sampling laws and
conditioned declarations are refused, naming them.

Call the prepared query with a packed point and an explicit random-number
generator. [`predictive_draws!`](@ref) fills existing response storage, and
[`predictive_laws`](@ref) exposes the corresponding Distributions laws.
"""
function prepare_predictive(built, plan::StructuralPlan; on_error = nothing)
    kernel = _prepare_wants(built, plan, predictive_node(built); on_error)
    return PredictiveQuery(kernel, predictive_targets(built, plan))
end

"""
    predictive_node(built) -> Symbol

The graph value of `built` (`build_kernel`'s result) that holds every
observation's law arguments: the value `prepare_predictive` evaluates. WANT
it in any cut of `built.spec`, or of a graph composed from it, beside other
values and with any HAVE that determines it (random effects, interventions or
design data as runtime inputs), and `vectorize` that cut over draws like any
other. Then turn its value into laws or draws with [`predictive_laws`](@ref),
[`predictive_draws`](@ref) or [`predictive_draws!`](@ref), given
[`predictive_targets`](@ref).

Use [`predictive_targets`](@ref) for the binding and retain the node in the
prepared cut. After vectorization, the `position` keyword of
[`predictive_draws`](@ref) selects one draw.

The value holds numbers only (one array per law argument), so a vectorized
cut stacks it on its trailing draw axis; its layout is otherwise not part of
the interface.
"""
function predictive_node(built)
    hasproperty(built, :spec) && haskey(built.spec.ports, :_ppl_predictive) ||
        throw(ArgumentError("[query] predictive_node needs a `build_kernel` " *
            "result, whose graph holds the observations' laws"))
    return :_ppl_predictive
end

"""
    predictive_targets(built, plan) -> NamedTuple

The shape each observation's draws take on the binding `plan` of the program
`built` was built from, keyed like `:pointwise`: the bound response's shape,
or, for a response `plan` leaves absent, the shape of the operands it
broadcasts with. A response holding one array per `@plate` index takes each
index's shape. For absent array cells the target has `kind = :cells` and
`dims = nothing`. The query reads each shape from the current law arguments.
A `response_cell_ranks` declaration adds the expected `rank` to this target.
Pass it to
[`predictive_laws`](@ref) and [`predictive_draws`](@ref) with the value of
[`predictive_node`](@ref) on a cut over the same design.
"""
function predictive_targets(built, plan::StructuralPlan)
    # Binding gives a flat absent response that shape; a response holding one
    # array per index is classified by the program the graph was built from.
    program = hasproperty(built, :program) ? _absent_typed_as(plan, built.program) : plan
    names = Symbol[_observation_name(plan, r.response) for r in plan.responses]
    targets = map(plan.responses) do r
        column = plan.columns[r.response]
        if _array_cell_response(program, r)
            dims = column isa _Absent ? nothing :
                Tuple{Vararg{Int}}[size(c) for c in column]
            T = column isa _Absent ? _valueless_response_eltype(r) : eltype(eltype(column))
            target = (kind = :cells, dims = dims, eltype = T)
            rank = get(_binding_cell_ranks(plan), r.response, nothing)
            return column isa _Absent && rank !== nothing ? (; target..., rank) : target
        end
        return (kind = :array, dims = size(column), eltype = eltype(column))
    end
    return NamedTuple{Tuple(names)}(Tuple(targets))
end

"""
    PredictiveLaws

The laws of one response's entries, shaped like the response
([`predictive_laws`](@ref)). Indexing builds that entry's Distributions.jl
law from the arguments the graph computed; nothing is stored per entry.
"""
struct PredictiveLaws{T,N,S,P} <: AbstractArray{T,N}
    source::S
    dims::NTuple{N,Int}
    positions::P
end

# `source` is one response's law columns (`_ppl_law_columns`); `indices`, for
# a ranged response, the response entry each column position belongs to.
function PredictiveLaws(source::NamedTuple, dims::NTuple{N,Int}, indices = nothing) where {N}
    positions = nothing
    if indices !== nothing
        positions = zeros(Int, dims)
        for (k, i) in enumerate(indices)
            positions[i] = k
        end
    elseif !isempty(source.law)
        shape = try
            Base.Broadcast.broadcast_shape(_law_shape(source), dims)
        catch
            nothing
        end
        shape == dims || throw(DimensionMismatch("[query] the observation " *
            "laws have shape $(_law_shape(source)), which does not broadcast to " *
            "the response's shape $dims (a vectorized cut's value needs " *
            "`position = k` to select draw k)"))
    end
    T = isempty(source.law) ? Any :
        Base.promote_op(_entry_law, typeof(source), NTuple{N,Int}, typeof(positions))
    (T === Union{} || !isconcretetype(T)) && (T = Any)
    return PredictiveLaws{T,N,typeof(source),typeof(positions)}(source, dims, positions)
end

# Every column has the law plate's shape.
_law_shape(source::NamedTuple) = size(first(only(values(source.law))))

Base.size(L::PredictiveLaws) = L.dims
Base.IndexStyle(::Type{<:PredictiveLaws}) = IndexCartesian()
function Base.getindex(L::PredictiveLaws{T,N}, I::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(L, I...)
    return _entry_law(L.source, I, L.positions)
end

_entry_law(source, I, positions) = _predictive_law(_law_cell(source, I, positions))

# The law plate position entry `I` reads: a ranged response's own position,
# or Julia's broadcast of the plate's shape over the response's.
function _law_position(source, I::Tuple, positions)
    if positions !== nothing
        k = positions[I...]
        k == 0 && throw(ArgumentError("[query] entry $I of the response is " *
            "not one its observation loop covers"))
        return length(first(only(values(source.law)))) == 1 ? (1,) : (k,)
    end
    shape = _law_shape(source)
    return ntuple(d -> shape[d] == 1 ? 1 : I[d], length(shape))
end

# One entry's law cell, as `_law_statement` writes it: the law, its
# arguments, then `evidence` and the bounds.
function _law_cell(source::NamedTuple, I::Tuple, positions)
    J = _law_position(source, I, positions)
    law = source.law
    cell = (; law = Val(only(keys(law))), map(a -> a[J...], only(values(law)))...)
    hasproperty(source, :evidence) || return cell
    ev = source.evidence
    return (; cell..., evidence = Val(only(keys(ev))), map(b -> b[J...], only(values(ev)))...)
end

# Without the Distributions.jl extension there is nothing to build a law with.
_predictive_law(cell) = throw(ArgumentError("predictive draws build each " *
    "observation's law with Distributions.jl: run `using Distributions` " *
    "(it loads ReactiveKernelsPPL's Distributions extension)"))

"""
    predictive_laws(value, targets; position = nothing) -> NamedTuple
    predictive_laws(q::PredictiveQuery, u) -> NamedTuple

The law of every observation, keyed like `:pointwise`: a lazy
[`PredictiveLaws`](@ref) array shaped like each response (a number bound to a
response is one observation, as in `:pointwise`), and a vector of them for a
response holding one array per `@plate` index.

After finite integer marginalization, these are each entry's marginal
mixture laws. Use `predictive_draws` for a joint draw: it chooses one integer
state for all entries before drawing their conditional observations.

`value` is the value of [`predictive_node`](@ref) in any cut, and `targets`
is [`predictive_targets`](@ref) of the design that cut evaluates. A cut
vectorized over draws returns the value stacked on its trailing axis:
`position = k` takes draw `k`'s laws, without copying. `q(u)`'s laws are
`predictive_laws(q, u)`.
"""
function predictive_laws(value::NamedTuple, targets::NamedTuple; position = nothing)
    value = position === nothing ? value : _at_position(value, position)
    if _integer_predictive(value)
        mixture = value._integer_mixture
        _check_integer_probabilities(mixture.probabilities)
        # Marginal laws describe individual entries. predictive_draws samples
        # a shared state first, retaining their joint dependence.
        active = findall(>(0), mixture.probabilities)
        components = [predictive_laws(_at_position(mixture.conditional, i), targets)
            for i in active]
        weights = mixture.probabilities[active]
        return map(keys(targets)) do name
            _integer_response_laws([component[name] for component in components], weights)
        end |> fields -> NamedTuple{keys(targets)}(fields)
    end
    return _predictive_entries(value, targets)
end

function _predictive_entries(value, targets; rng = nothing)
    names = keys(targets)
    keys(value) == names || throw(ArgumentError("[query] the predictive value " *
        "holds the laws of $(keys(value)), the targets $(names): pass the targets " *
        "of the design the value's cut evaluates"))
    any(entry -> hasproperty(entry, :_integer_element), value) ||
        return NamedTuple{names}(map(k -> _response_laws(value[k], targets[k]), names))
    choices = rng === nothing ? nothing : Dict{Symbol,Vector{Int}}()
    return NamedTuple{names}(map(names) do k
        entry = value[k]
        hasproperty(entry, :_integer_element) || return _response_laws(entry, targets[k])
        name, record = only(pairs(entry._integer_element))
        p = record.probabilities
        nstates = size(p, ndims(p))
        weights = reshape(p, prod(size(p)[1:end-1]), nstates)
        dims = targets[k].dims
        prod(dims) == size(weights, 1) || throw(DimensionMismatch(
            "[query] response `$k` and integer array `$name` have different element counts"))
        0 in dims && return PredictiveLaws((; law = NamedTuple()), dims)
        laws = [_response_laws(_at_position(record.conditional, j), targets[k])
            for j in axes(weights, 2)]
        rng === nothing && return _integer_response_laws(laws, weights)
        indices = get!(choices, name) do
            _membership_draws(rng, weights)
        end
        return map(I -> laws[indices[LinearIndices(dims)[I]]][I], CartesianIndices(dims))
    end)
end

_integer_predictive(value::NamedTuple) = keys(value) == (:_integer_mixture,) &&
    hasproperty(value._integer_mixture, :conditional) &&
    hasproperty(value._integer_mixture, :probabilities)

struct IntegerPredictiveLaws{N,C,W} <: AbstractArray{Any,N}
    components::C
    weights::W
end
function _integer_response_laws(components::AbstractVector{<:AbstractArray}, weights)
    first_law = first(components)
    all(c -> size(c) == size(first_law), components) || throw(DimensionMismatch(
        "[query] integer states give different predictive response shapes"))
    return IntegerPredictiveLaws{ndims(first_law),typeof(components),typeof(weights)}(
        components, weights)
end
function _integer_response_laws(components::AbstractVector{<:AbstractVector{<:PredictiveLaws}}, weights)
    return [_integer_response_laws([c[i] for c in components], weights)
        for i in eachindex(first(components))]
end
Base.size(L::IntegerPredictiveLaws) = size(first(L.components))
Base.IndexStyle(::Type{<:IntegerPredictiveLaws}) = IndexCartesian()
function Base.getindex(L::IntegerPredictiveLaws{N}, I::Vararg{Int,N}) where {N}
    @boundscheck checkbounds(L, I...)
    return _integer_entry_mixture(L.components, L.weights, CartesianIndex(I))
end
_integer_entry_mixture(components, weights::AbstractVector, I) =
    _predictive_mixture([component[I] for component in components], weights)
function _integer_entry_mixture(components, weights::AbstractMatrix, I)
    row = view(weights, LinearIndices(first(components))[I], :)
    _check_integer_probabilities(row)
    active = findall(>(0), row)
    return _predictive_mixture([components[j][I] for j in active], row[active])
end
_predictive_mixture(components, weights) = throw(ArgumentError(
    "predictive laws need `using Distributions`"))

function _check_integer_probabilities(weights)
    all(p -> isfinite(p) && p >= 0, weights) && sum(weights) > 0 ||
        throw(ArgumentError("[query] the integer posterior is undefined"))
    return nothing
end
function _integer_draw_index(rng, weights)
    _check_integer_probabilities(weights)
    return only(_membership_draws(rng, reshape(vec(weights), 1, :)))
end
function _predictive_draw_laws(value, targets, rng; position = nothing)
    value = position === nothing ? value : _at_position(value, position)
    if _integer_predictive(value)
        mixture = value._integer_mixture
        index = _integer_draw_index(rng, mixture.probabilities)
        return _predictive_draw_laws(_at_position(mixture.conditional, index), targets, rng)
    end
    return _predictive_entries(value, targets; rng)
end
predictive_laws(q::PredictiveQuery, u::AbstractVector) =
    predictive_laws(Base.invokelatest(q.kernel, u), q.targets)
predictive_laws(q::PredictiveQuery, u::AbstractVector, discrete::NamedTuple) =
    predictive_laws(Base.invokelatest(q.kernel, u, discrete), q.targets)

# Draw `k` of a vectorized cut's value: every leaf at position `k` of its
# trailing axis.
_at_position(x::Union{Tuple,NamedTuple}, k) = map(v -> _at_position(v, k), x)
function _at_position(x::AbstractArray, k::Integer)
    checkbounds(Bool, axes(x, ndims(x)), k) || throw(BoundsError(x, (k,)))
    return selectdim(x, ndims(x), k)
end

function _response_laws(entry, target)
    if target.kind === :cells
        if !hasproperty(entry, :sizes)
            if hasproperty(target, :rank) && !isempty(entry.law) && prod(_law_shape(entry)) > 0
                throw(DimensionMismatch("[query] the laws are scalar per index, " *
                    "the binding declared cell rank $(target.rank)"))
            end
            return [PredictiveLaws(entry, d) for d in something(target.dims, Tuple{Vararg{Int}}[])]
        end
        sizes = entry.sizes
        ndims(sizes) == 2 || throw(DimensionMismatch("[query] the observation " *
            "laws hold $(ndims(sizes) - 2) more axes than one design's: a " *
            "vectorized cut's value needs `position = k` to select draw k"))
        if hasproperty(target, :rank) && !isempty(axes(sizes, 2)) && size(sizes, 1) != target.rank
            throw(DimensionMismatch("[query] the law arguments have cell rank " *
                "$(size(sizes, 1)), the binding declared $(target.rank)"))
        end
        dims = target.dims === nothing ?
            [Tuple(view(sizes, :, i)) for i in axes(sizes, 2)] : target.dims
        length(dims) == size(sizes, 2) || throw(DimensionMismatch(
            "[query] the observation laws have $(size(sizes, 2)) indices, the " *
            "response $(length(dims))"))
        laws = PredictiveLaws[]
        offset = 0
        for i in axes(sizes, 2)
            shape = Tuple(view(sizes, :, i))
            n = prod(shape)
            push!(laws, PredictiveLaws(_index_source(entry, offset, shape), dims[i]))
            offset += n
        end
        return laws
    end
    indices = hasproperty(entry, :indices) ? entry.indices : nothing
    return PredictiveLaws(entry, target.dims, indices)
end

# Index `i`'s columns of a response holding one array per index: its plate
# cells, in place.
function _index_source(entry, offset, shape)
    columns(nt) = map(c -> reshape(view(c, offset+1:offset+prod(shape)), shape), nt)
    law = map(columns, entry.law)
    hasproperty(entry, :evidence) || return (; law)
    return (; law, evidence = map(columns, entry.evidence))
end

"""
    predictive_draws(value, targets, rng; position = nothing) -> NamedTuple
    (q::PredictiveQuery)(u, rng) -> NamedTuple

One posterior-predictive draw of every observation, keyed like `:pointwise`
and shaped like the responses, from the laws [`predictive_laws`](@ref) gives
for `value`, `targets` and `position`. `q(u, rng)` draws at the parameters
`u`. Entries are drawn in order (column-major, then index by index for a
response holding one array per index), so a seeded `rng` reproduces the
draws, and passing a copy of one RNG at every posterior draw reuses one
stream.
"""
predictive_draws(value::NamedTuple, targets::NamedTuple, rng; position = nothing) =
    _draws(rng, _predictive_draw_laws(value, targets, rng; position), targets)
(q::PredictiveQuery)(u::AbstractVector, rng) =
    predictive_draws(Base.invokelatest(q.kernel, u), q.targets, rng)
(q::PredictiveQuery)(u::AbstractVector, discrete::NamedTuple, rng) =
    predictive_draws(Base.invokelatest(q.kernel, u, discrete), q.targets, rng)

_draws(rng, laws::NamedTuple, targets::NamedTuple) =
    NamedTuple{keys(laws)}(map(k -> _draw(rng, laws[k], targets[k].eltype), keys(laws)))

# An empty response draws nothing, and keeps its element type.
_draw(rng, L::AbstractArray, T) = isempty(L) ? Array{T}(undef, size(L)) :
    [rand(rng, L[I]) for I in CartesianIndices(L)]
_draw(rng, L::AbstractVector{<:PredictiveLaws}, T) = [_draw(rng, Li, T) for Li in L]

"""
    predictive_draws!(out::NamedTuple, value, targets, rng; position = nothing) -> out
    predictive_draws!(out::NamedTuple, q::PredictiveQuery, u, rng) -> out

Draw every observation into `out` (a result of [`predictive_draws`](@ref) or
`q(u, rng)`, or arrays of the same shapes), reusing its storage.
"""
predictive_draws!(out::NamedTuple, value::NamedTuple, targets::NamedTuple, rng;
        position = nothing) =
    _draws!(rng, out, _predictive_draw_laws(value, targets, rng; position))
predictive_draws!(out::NamedTuple, q::PredictiveQuery, u::AbstractVector, rng) =
    predictive_draws!(out, Base.invokelatest(q.kernel, u), q.targets, rng)
predictive_draws!(out::NamedTuple, q::PredictiveQuery, u::AbstractVector,
        discrete::NamedTuple, rng) =
    predictive_draws!(out, Base.invokelatest(q.kernel, u, discrete), q.targets, rng)

function _draws!(rng, out::NamedTuple, laws::NamedTuple)
    for k in keys(laws)
        _draw!(rng, getproperty(out, k), laws[k])
    end
    return out
end

function _draw!(rng, out::AbstractArray, L::AbstractArray)
    size(out) == size(L) || throw(DimensionMismatch("[query] the output has " *
        "shape $(size(out)), the response $(size(L))"))
    for I in CartesianIndices(L)
        out[I] = rand(rng, L[I])
    end
    return out
end
function _draw!(rng, out::AbstractVector, L::AbstractVector{<:PredictiveLaws})
    length(out) == length(L) || throw(DimensionMismatch("[query] the output " *
        "has $(length(out)) indices, the response $(length(L))"))
    foreach((o, Li) -> _draw!(rng, o, Li), out, L)
    return out
end
