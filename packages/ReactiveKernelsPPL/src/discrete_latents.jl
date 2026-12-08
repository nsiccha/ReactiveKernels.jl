# ── Posteriors of summed-out discrete latents ──────────────────────────
#
# Two observation laws sum a discrete latent out of the density:
#
# - a whole-event hidden Markov observation (`y ~ LogDensity(law, …)` with one
#   of DistributionKernels' hidden Markov laws) sums over the state path;
# - a finite-mixture response (`y .~ MixtureModel(…)`) sums over each
#   observation's component.
#
# The graph computes each latent's posterior given the parameters, as a value
# of the parameters like any other: the hidden Markov law's state-posterior
# twin (`hmm_state_posterior_name`) on the same arguments, and each mixture
# observation's normalized weighted component terms. Drawing a latent happens
# at the query boundary in ordinary Julia, as for predictive draws (user
# decision `ReactiveKernels:snag.predictive-rng-f-f51c6561/decisions/2026-10-21T10-08-19-848-05ameuz`):
# no RNG enters an RK kernel, and the sampler's density and gradients are
# untouched, since the latents node is a separate WANT.

_membership_name(label::Symbol) = Symbol(:_ppl_membership_, label)
_hidden_state_name(name::Symbol) = Symbol(:_ppl_hidden_states_, name)

# A mixture response whose observations each have one component posterior:
# every observation is one draw from the mixture, which censoring, truncation
# or a weight may wrap (`_mixture_plate_stmts`).
_mixture_memberships(r::LikelihoodSpec, plan::StructuralPlan) =
    r.mi_jobs === nothing && r.range === nothing &&
    !haskey(plan.columns, _observed_mask_name(r.response)) &&
    !_cell_broadcast_response(plan, r)

function _membership_entry!(latents, uncovered, r::LikelihoodSpec, rs::Vector{Expr})
    r.family === MixtureFam || return nothing
    name = _membership_name(r.label)
    if !any(st -> _assigned_name(st) === name, rs)
        push!(uncovered, r.response)
        return nothing
    end
    K = _mixture_component_count(r)
    matrix = GlobalRef(@__MODULE__, :_ppl_membership_matrix)
    push!(latents, r.response =>
        :((; probabilities = $matrix($name, $(GlobalRef(Base, :Val))($K)))))
    return nothing
end

# The state-posterior twin of a hidden Markov observation, called on the
# observation and the law's own arguments; other external observations have
# no summed-out latent.
function _hidden_state_entry!(stmts, latents, uncovered, plan::StructuralPlan, p)
    graph_density = _external_graph_density(p.args)
    graph_density === nothing && return nothing
    endpoint = graph_density.endpoint
    endpoint isa GlobalRef || return nothing
    twin = DistributionKernelSources.hmm_state_posterior_name(
        getglobal(endpoint.mod, endpoint.name))
    twin === nothing && return nothing
    if p.args.broadcast || _cell_broadcast_observation(plan, p.name)
        push!(uncovered, p.name)
        return nothing
    end
    call = _external_graph_density_call(
        (; graph_density..., endpoint = GlobalRef(DistributionKernelSources, twin)),
        Any[p.name, _external_arguments(p.args)[graph_density.first_argument:end]...],
        _external_keywords(p.args))
    name = _hidden_state_name(p.name)
    call[end] = :($name = $(call[end]))
    append!(stmts, call)
    push!(latents, p.name => name)
    return nothing
end

# The `_ppl_latents` node, only in programs with a summed-out latent.
function _latents_statement!(stmts, latents, uncovered)
    isempty(latents) && isempty(uncovered) && return stmts
    value = isempty(uncovered) ?
        Expr(:tuple, (Expr(:(=), name, v) for (name, v) in latents)...) :
        Expr(:call, GlobalRef(@__MODULE__, :_ppl_latents_unsupported),
            Expr(:tuple, QuoteNode.(uncovered)...))
    push!(stmts, Expr(:(=), :_ppl_latents, value))
    return stmts
end

_ppl_latents_unsupported(names::Tuple) = throw(ContractValidationError(
    "[query] discrete-latent posteriors cover whole-event hidden Markov " *
    "observations (`y ~ LogDensity(normal_hmm_logdensity, …)` and the other RK " *
    "hidden Markov laws) and finite-mixture responses (`y .~ MixtureModel(…)`, " *
    "also censored, truncated, interval-censored or weighted). This program " *
    "sums out a latent it cannot recover for " * join(names, ", ") *
    ". Not covered yet: hidden Markov observations inside `@plate` cells or " *
    "dotted, and mixture responses with missing entries, ranges, packed rows " *
    "or one array per `@plate` index."))

# One observation's posterior over the mixture's components, from its
# weighted component terms `log(w_k) + log P_k(observed event)`.
function _ppl_membership_probabilities(scores::NTuple{K,Real}) where {K}
    top = maximum(scores)
    isfinite(top) || return _ppl_membership_nan(Val(K))
    weights = map(s -> exp(Float64(s) - top), scores)
    total = sum(weights)
    return map(w -> w / total, weights)
end
_ppl_membership_nan(::Val{K}) where {K} = ntuple(_ -> NaN, Val(K))

# The membership plate's per-observation tuples as an observations ×
# components matrix, rows in the response's (column-major) order.
function _ppl_membership_matrix(cells::AbstractArray, ::Val{K}) where {K}
    out = Matrix{Float64}(undef, length(cells), K)
    for (i, cell) in enumerate(cells), k in 1:K
        out[i, k] = cell[k]
    end
    return out
end

# ── Query surface ───────────────────────────────────────────────────────

"""
    DiscreteLatentQuery

A prepared query of the posteriors of a program's summed-out discrete latents
(`prepare_discrete_latents`). `q(u)` returns them at the parameters `u`;
[`discrete_latent_draws`](@ref) draws the latents. Not thread-safe: prepare
one per thread.
"""
struct DiscreteLatentQuery{K}
    kernel::K
end

"""
    prepare_discrete_latents(built, plan) -> DiscreteLatentQuery

Prepare the posteriors of the discrete latents `plan` sums out, on the graph
`built` (`build_kernel` of a binding of the same program). The query returns
a `NamedTuple`:

- for integer declarations eliminated by `marginalize`, `parameters` holds
  `values`, a named tuple of integer state columns, and `probabilities`, their
  joint posterior weights. Both have one axis per eliminated declaration.
  Nested submodel names stay nested inside `values`. An integer array summed
  out element by element has its record under `parameters.elements` (keyed by
  its author path, `parameters.elements.z`): `values`, the support values, and
  `probabilities`, the array's axes and then one over `values` (for a vector,
  `probabilities[i, j]` is the probability that `z[i] == values[j]`). When
  scalars are eliminated beside it, both carry a trailing axis over the
  scalars' joint states;

- for a whole-event hidden Markov observation (`y ~ LogDensity(law, …)` with
  one of `DistributionKernelSources`' hidden Markov laws), the law's state
  posterior: `probabilities[t, k]`, the probability of state `k` at step `t`
  given every observation; `log_filtered[t, k]`, its log probability given
  the first `t` steps; and the `log_transition` weights the law reads;
- for a finite-mixture response (`y .~ MixtureModel(…)`),
  `probabilities[i, k]`, the probability that observation `i` (in the
  response's column-major order) came from component `k`. It is proportional
  to `w_k` times component `k`'s probability of what was observed: its
  density at `y[i]`; for `censored`, its CDF at the lower bound for an
  observation at or below it and its probability of reaching the upper bound
  for one at or above it; for `interval_censored`, its mass over the
  observation's interval. A `truncated` window's normalizer, the mixture's
  own, is common to every component, so the terms are the densities (binding
  refuses an observation outside the window).
  A `weighted` observation's weight scales its whole log density and leaves
  its membership unchanged.

When integer parameters are eliminated beside observation latents, those
latents' conditional records are under `_conditional`, stacked on a trailing
joint-state axis. `discrete_latent_draws` chooses the integer state once and
then draws every observation latent from its record for that same state.
Such joint draws separate the two namespaces as `parameters` and `observations`.

At posterior draws of the parameters these are the latents' conditional
posteriors; [`discrete_latent_draws`](@ref) draws the latents themselves, so
parameter and latent draws together are exact draws from the joint
posterior.

Call the prepared query at an unconstrained point to obtain the latent
probabilities. Pass the query, point, and an explicit random-number generator
to [`discrete_latent_draws`](@ref) for a sampled state path.

A program with no summed-out latent has none to prepare, and one whose
latents are not covered (hidden Markov observations in `@plate` cells or
dotted; mixtures with missing entries, ranges, packed rows or arrays per
index) is refused, naming them.
"""
function prepare_discrete_latents(built, plan::StructuralPlan; on_error = nothing)
    kernel = _prepare_wants(built, plan, discrete_latents_node(built); on_error)
    return DiscreteLatentQuery(kernel)
end

(q::DiscreteLatentQuery)(u::AbstractVector) = Base.invokelatest(q.kernel, u)
(q::DiscreteLatentQuery)(u::AbstractVector, discrete::NamedTuple) =
    Base.invokelatest(q.kernel, u, discrete)

"""
    discrete_latents_node(built) -> Symbol

The graph value of `built` that holds the posteriors of its summed-out
discrete latents: the value `prepare_discrete_latents` evaluates. WANT it in
any cut of `built.spec` beside other values, and `vectorize` that cut over
draws; its leaves are numeric arrays, stacked on a trailing draw axis. Draw
the latents of draw `k` with `discrete_latent_draws(value, rng; position = k)`.
"""
function discrete_latents_node(built)
    hasproperty(built, :spec) || throw(ArgumentError("[query] " *
        "discrete_latents_node needs a `build_kernel` result"))
    haskey(built.spec.ports, :_ppl_latents) || throw(ContractValidationError(
        "[query] this program sums out no discrete latent: it has no whole-event " *
        "hidden Markov observation (`y ~ LogDensity(normal_hmm_logdensity, …)` " *
        "and the other RK hidden Markov laws) and no finite-mixture response " *
        "(`y .~ MixtureModel(…)`)"))
    return :_ppl_latents
end

"""
    discrete_latent_draws(q::DiscreteLatentQuery, u, rng) -> NamedTuple
    discrete_latent_draws(value, rng; position = nothing) -> NamedTuple

One exact draw of every summed-out discrete latent from its posterior, keyed
like the posteriors: a hidden Markov observation's state path
(`Vector{Int}`, one state per step; `draw_hmm_states`) and a mixture
response's components (`Vector{Int}`, one per observation, drawn
independently). `value` is the value of [`discrete_latents_node`](@ref) in
any cut; `position = k` selects draw `k` of a vectorized cut. Only `rng`
supplies randomness, in key order, so a seeded `rng` reproduces the draws.
Eliminated integer parameters are drawn jointly and returned under
`parameters`, with their author names and nested submodel namespaces.
"""
discrete_latent_draws(q::DiscreteLatentQuery, u::AbstractVector, rng) =
    discrete_latent_draws(q(u), rng)
discrete_latent_draws(q::DiscreteLatentQuery, u::AbstractVector,
        discrete::NamedTuple, rng) = discrete_latent_draws(q(u, discrete), rng)
function discrete_latent_draws(value::NamedTuple, rng; position = nothing)
    value = position === nothing ? value : _at_position(value, position)
    if hasproperty(value, :_conditional) && hasproperty(value, :parameters) &&
            hasproperty(value.parameters, :values)
        parameters, index = _integer_parameter_draws(rng, value.parameters)
        conditional = discrete_latent_draws(_at_position(value._conditional, index), rng)
        return (; parameters, observations = conditional)
    end
    return map(posterior -> _latent_draw(rng, posterior), value)
end

function _latent_draw(rng, posterior::NamedTuple)
    if hasproperty(posterior, :log_filtered)
        return DistributionKernelSources.draw_hmm_states(rng, posterior)
    elseif hasproperty(posterior, :values) || hasproperty(posterior, :elements)
        return first(_integer_parameter_draws(rng, posterior))
    end
    return _membership_draws(rng, posterior.probabilities)
end

# Marginalized integers: one joint state of the scalars, then every element
# of each summed-out array from its own posterior given that state.
function _integer_parameter_draws(rng, posterior::NamedTuple)
    index = nothing
    scalars = (;)
    if hasproperty(posterior, :values)
        index = _integer_draw_index(rng, vec(posterior.probabilities))
        scalars = _integer_state_at(posterior.values, index)
    end
    hasproperty(posterior, :elements) || return scalars, index
    return _merge_paths(scalars, _integer_element_draws(rng, posterior.elements, index)), index
end

_integer_element_draws(rng, records::NamedTuple, index) = hasproperty(records, :probabilities) ?
    _integer_element_draw(rng, records, index) :
    map(record -> _integer_element_draws(rng, record, index), records)
# `values` holds the support values (a trailing joint-state axis when the
# element posteriors depend on summed-out scalars); `probabilities` the
# elements' posteriors, the values on its last axis before that state axis.
function _integer_element_draw(rng, record::NamedTuple, index)
    values, probabilities = record.values, record.probabilities
    if ndims(values) == 2
        values = selectdim(values, 2, index)
        probabilities = selectdim(probabilities, ndims(probabilities), index)
    end
    shape = size(probabilities)[1:end-1]
    choices = _membership_draws(rng, reshape(probabilities, :, size(probabilities, ndims(probabilities))))
    return reshape([values[j] for j in choices], shape)
end

_merge_paths(a::NamedTuple, b::NamedTuple) = merge(a, NamedTuple{keys(b)}(map(keys(b)) do k
    haskey(a, k) && a[k] isa NamedTuple && b[k] isa NamedTuple ? _merge_paths(a[k], b[k]) : b[k]
end))

_integer_state_at(columns::NamedTuple, index) = map(c -> _integer_state_at(c, index), columns)
_integer_state_at(column::AbstractArray, index) = column[index]

function _membership_draws(rng, probabilities::AbstractMatrix)
    out = Vector{Int}(undef, size(probabilities, 1))
    for i in eachindex(out)
        u = rand(rng)
        accumulated = 0.0
        out[i] = 0
        for k in axes(probabilities, 2)
            p = probabilities[i, k]
            isfinite(p) && p >= 0 || throw(ArgumentError("[query] observation $i " *
                "has component probability $p: its component posterior is undefined"))
            accumulated += p
            p > 0 && (out[i] = k)
            u < accumulated && p > 0 && break
        end
        out[i] == 0 && throw(ArgumentError("[query] observation $i has no " *
            "component with positive posterior probability"))
    end
    return out
end
