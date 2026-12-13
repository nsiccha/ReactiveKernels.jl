"""
    PPLMacro

**⚠️ EXPERIMENTAL — NOT REVIEWED / NOT APPROVED. Do NOT build on this.**

An in-progress, RK-native, StanBlocks-*like* declarative PPL front-end (first
cut). It is deliberately **not exported** from `ReactiveKernelsPPLExamples` and
is **not part of the consumer API** — the `reactivekernels-use` skill does not
mention it — so no consuming agent picks it up and it introduces no churn while
unreviewed. Reach it only via the fully qualified
`ReactiveKernelsPPLExamples.PPLMacro.@ppl`. The surface may still change; do not
depend on it until it has been reviewed and approved.

`@ppl` owns a small PPL AST plus a posterior-mode parameter/observation analysis
and lowers a declarative `~` model into an ordinary `ReactiveKernels.@kernel`
have→want graph that exposes the canonical `PPLWorkflow.PPL_NODES` node set
(`ppl_workflow.jl`), so a macro-produced model is queried exactly like a
hand-authored one — e.g. `prepare(model; have, want = PPLWorkflow.workflow_wants(:sampler))`.
It is built entirely on ReactiveKernels' PUBLIC surface (`@kernel` / `prepare` /
`plan` / `plate`) plus the reusable distribution-kernel objects — nothing lives
in ReactiveKernels core.

The surface mirrors StanBlocks (`@slic`) for typed-LHS `name` / `name::real` /
`name::vector[size]`; support constraints use the rk-native `positive(dist(…))`
and `stan_positive(dist(…))` combinators (PROVISIONAL — decision `1uczi8y`
resolved "no preference; do whatever for now, mark provisional"). No invented
`::positive` / `name[size]` forms, and (per user review) no `lower=`
distribution keyword.

Decisions: build GO `2026-09-06T14-20-02-559-1r5p4j1`; scope MINIMAL
`2026-09-06T14-20-27-206-0wqzaq4`.

# First-cut scope

- Scalar parameters take one packed-unconstrained coordinate, with support
  inferred from the sampling distribution and the matching transform +
  log-Jacobian authored in both directions — real (`normal` / `cauchy` /
  `laplace`, identity), positive (`exponential` / `gamma` / `lognormal` /
  `inverse_gamma`, log/exp), unit (`beta`, logit/logistic).
- **Discrete latents** (`bernoulli`): a `~`-declared parameter with a discrete
  family is a Gibbs-only latent — it takes NO unconstrained coordinate and NO
  transform, is carried as its own typed HAVE port (Bernoulli → `Bool`, used
  Bool-naturally as e.g. `ifelse(z, …)`), and its prior contributes
  `dist.logpdf(z)`. Sampled by enumeration (`PPLGibbs`). First cut: scalar.
- **Vector parameters** — StanBlocks typed-LHS `name::vector[size] ~ dist(…)`
  (real support) — take a packed slice of `size` coordinates (`size` a data
  argument or literal; the packed layout tracks a running offset), and their
  prior is the summed per-element authored `plate`.
- **Support constraints use the rk-native `positive(dist(…))` and
  `stan_positive(dist(…))` combinators** (PROVISIONAL, decision `1uczi8y`):
  a naturally-positive family (`exponential`/`gamma`/`lognormal`) already
  implies positive support. For a real-support family, `positive(...)` is a
  **proper half distribution** whose prior adds `-log(1 - cdf(0))` via the
  family's own `.cdf` — e.g. `sigma ~ positive(normal(0, 5))` (half-Normal),
  `tau ~ positive(cauchy(0, 5))` (half-Cauchy). `stan_positive(...)`
  constrains support identically but keeps Stan's lower-bound kernel
  convention: the bare symmetric prior, with no `+log(2)`.
- **Improper / flat priors** (Stan's "no prior statement"): `x ~ flat()` declares
  a real-support latent with a ZERO prior contribution — it still takes an
  unconstrained coordinate (identity transform). `positive(flat())` gives
  positive support (log transform + Jacobian, flat on the CONSTRAINED scale, as
  in Stan's `real<lower=0>` with no prior); a real-support `flat()` vector is
  allowed too. PROVISIONAL spelling (decision `1uczi8y`), parallel to the
  `positive(dist(…))` combinator. This is the dominant posteriordb coverage gap
  (unblocks 12 of the 17-model expressibility set: earn_height / logmesquite /
  kidscore_* flat coefficients, kilpisjarvi flat `sigma`, …).
- `parameters` has two producers (constrain-only, and joint with `log_jacobian`
  so a params+Jacobian query shares the transform) plus named-latent inverse
  edges, so a packed, named-latent, or `parameters` HAVE boundary all route
  without recomputation or a `log(exp(x))` round trip.
- One or more **observation** streams: a `~` whose LHS is a signature (data)
  argument, lowered to an authored `plate` — the atomic referenced values are
  threaded in and the argument expressions rebuilt per cell, so a linear
  predictor is computed element-wise — summed to the buffer-free `likelihood`.
- Emits exactly the canonical nodes: `parameters`, `log_jacobian`, `prior`,
  `pointwise`, `likelihood`, `unconstrained_prior`, `constrained_logdensity`,
  `posterior`. Queried the usual way, e.g.
  `prepare(model; have = (:unconstrained, data...), want = :posterior)`.

Constrained (positive/unit) vector parameters, general bounded/interval
truncation, transforms via the `ReactiveKernels:ppl:bijectors` objects (currently
authored inline, matching the hand-written examples), and user PPL-AST
transformations are follow-up increments (todo
`2026-09-06T15-02-44-929-0mw9lhd`).

Reproduces the hand-written `beta_binomial`, `poisson_gamma`, `linear_regression`,
and `eight_schools` example densities exactly (density parity).
"""
module PPLMacro

import ..PPLWorkflow

export @ppl

# The canonical node names `@ppl` emits. Kept in lockstep with the committed
# `PPLWorkflow.PPL_NODES` contract (`ppl_workflow.jl`) by the guard below — a
# drift in the contract fails loudly at load rather than silently emitting a
# graph that a `PPLWorkflow.workflow_wants` cut can no longer address.
const PPL_NODE_NAMES = (:parameters, :log_jacobian, :prior, :pointwise,
                        :likelihood, :unconstrained_prior,
                        :constrained_logdensity, :posterior)
@assert Tuple(values(PPLWorkflow.PPL_NODES)) == PPL_NODE_NAMES

# Parameter-support inferred from the sampling distribution, driving the
# unconstrained↔constrained transform + log-Jacobian:
#   :real     — identity (the packed coordinate IS the value), Jacobian 0
#   :positive — log/exp,   Jacobian = log_x
#   :unit     — logit/logistic, Jacobian = log(x) + log1p(-x)
# Explicit constraint overrides (e.g. a half-Cauchy: Cauchy prior on positive
# support) and bounded/other families are a follow-up increment.
const _SUPPORT = Dict{Symbol,Symbol}(
    :normal => :real, :cauchy => :real, :laplace => :real,
    :exponential => :positive, :gamma => :positive, :lognormal => :positive,
    :beta => :unit, :inverse_gamma => :positive,
)

# Discrete latent families — a `~`-declared parameter whose family is discrete is
# a Gibbs-only latent: it takes NO unconstrained coordinate and NO transform, is
# carried as its own Int-valued HAVE port (like data, but a latent), and is
# sampled by enumeration (PPLGibbs). Its prior contributes `dist.logpdf(z)`.
const _DISCRETE = Set{Symbol}((:bernoulli,))

# The Julia type a discrete latent's HAVE port takes — it must match the family's
# `logpdf` argument type, and is the type the latent is used at in the model body
# (Bernoulli's `observed` is `Bool`, natural for `ifelse(z, …)` selection).
const _DISCRETE_TYPE = Dict{Symbol,Symbol}(:bernoulli => :Bool)

struct _Param
    name::Symbol
    dist::Any        # the dist-call Expr, e.g. :(normal(0.0, 5.0))
    support::Symbol  # EFFECTIVE support: :real / :positive / :unit (continuous),
                     # or :discrete for a Gibbs-only discrete latent
    size::Any        # `nothing` for a scalar; a size expression for a vector
    truncate::Bool   # a constraint restricting the family's natural support (a
                     # half distribution): add -log(1 - cdf(0)) to the prior
    discrete::Bool   # a discrete latent: no unconstrained coordinate/transform,
                     # carried as an Int-valued HAVE port, sampled by enumeration
    improper::Bool   # a flat/improper prior (`flat()`): the latent is declared —
                     # it takes an unconstrained coordinate, the support transform,
                     # and the transform's log-Jacobian — but contributes 0 to :prior
    stan_half::Bool  # a constrained real-support prior under Stan's lower-bound
                     # kernel convention: keep the bare symmetric density and add
                     # no `-log(1 - cdf(0))` normalization
end

# Running packed-offset arithmetic that stays a literal while every preceding
# parameter is scalar and becomes an expression once a runtime-sized vector
# parameter shifts the layout.
_offset_add(off::Int, n::Int) = off + n
_offset_add(off, n) = :( $(off) + $(n) )

struct _Obs
    data::Symbol     # the observed (data) argument name
    dist::Any        # the dist-call Expr referencing parameters / data
end

# --- Experimental structure descriptor (for the PPL Gibbs conjugacy layer) ---
# `@ppl` lowers to an opaque `KernelSpec` that no longer carries the PPL-level
# structure — which family each latent has, how it enters each likelihood. The
# Gibbs layer's automatic conjugacy detection needs exactly that, so `@ppl` ALSO
# registers a lightweight descriptor keyed by the produced model. This is an
# INTERNAL introspection surface (NOT the model-authoring syntax the user is
# particular about); reach it via `PPLMacro.model_info(model)`. Experimental —
# may change alongside the rest of the front-end.
struct ParamInfo
    name::Symbol
    prior_family::Symbol
    prior_args::Vector{Any}   # each prior argument as source AST (Symbol / literal / Expr)
    support::Symbol           # :real / :positive / :unit
    is_vector::Bool
end
struct ObsInfo
    data::Symbol
    family::Symbol
    args::Vector{Any}         # each likelihood argument as source AST
end
struct PPLModelInfo
    params::Vector{ParamInfo}
    obs::Vector{ObsInfo}
end

const _MODEL_INFO = Base.IdDict{Any,PPLModelInfo}()
_register_model_info!(model, info::PPLModelInfo) = (_MODEL_INFO[model] = info; model)

"""
    PPLMacro.model_info(model) -> PPLModelInfo

The experimental structure descriptor for an `@ppl` `model`: its parameters and
observation streams, each carrying the distribution family and the source ASTs
of its arguments. Used by the PPL Gibbs layer for automatic conjugacy detection.
Throws (`KeyError`) if `model` was not produced by `@ppl`.
"""
model_info(model) = _MODEL_INFO[model]
has_model_info(model) = haskey(_MODEL_INFO, model)

_is_line(x) = x isa LineNumberNode

# `arg` may be a bare Symbol or `name::Type`; return the bound name.
_arg_name(a::Symbol) = a
function _arg_name(a::Expr)
    a.head === :(::) || error("@ppl: unsupported argument form $(a)")
    a.args[1]::Symbol
end

_call_head(rhs) = (rhs isa Expr && rhs.head === :call) ? rhs.args[1] : nothing
_call_args(rhs) = rhs.args[2:end]

# StanBlocks-faithful `~` left-hand side: `name`, `name::real`, or
# `name::vector[size]` (typed-LHS, as in `@slic`). Returns (name, kind, size).
function _parse_lhs(lhs)
    if lhs isa Symbol
        return (lhs, :scalar, nothing)
    elseif lhs isa Expr && lhs.head === :(::) && length(lhs.args) == 2 &&
            lhs.args[1] isa Symbol
        name, typ = lhs.args[1], lhs.args[2]
        if typ === :real
            return (name, :scalar, nothing)
        elseif typ isa Expr && typ.head === :ref && length(typ.args) == 2 &&
                typ.args[1] === :vector
            return (name, :vector, typ.args[2])
        else
            error("@ppl (first cut): unsupported typed-LHS `$(lhs)`; use `name`, " *
                  "`name::real`, or `name::vector[size]` (StanBlocks typed-LHS).")
        end
    else
        error("@ppl: `~` left-hand side must be `name`, `name::real`, or " *
              "`name::vector[size]`, got `$(lhs)`.")
    end
end

# Parse the `~` right-hand side. A bare `dist(args...)` uses the family's natural
# support; the rk-native `positive(dist(args...))` combinator constrains it to
# positive support as a proper half when the family's natural support is the
# whole line. `stan_positive(dist(args...))` uses the same constraint but Stan's
# lower-bound kernel prior (no normalization). Returns (dist-head, positional RK
# dist call, constraint).
#
# PROVISIONAL constraint spelling — decision `1uczi8y` resolved "(no preference);
# do whatever for now, mark it provisional". The `positive(…)` combinator is the
# recommended rk-native form (it composes transparent kernel objects rather than
# bolting a keyword onto the dist call); the final spelling may still change.
function _parse_dist(rhs)
    if rhs isa Expr && rhs.head === :call && rhs.args[1] === :stan_positive
        length(rhs.args) == 2 || error(
            "@ppl: `stan_positive(dist(…))` takes exactly one distribution " *
            "argument, got `$(rhs)`.")
        (head, call) = _dist_call(rhs.args[2])
        return (head, call, :stan_positive)
    end
    if rhs isa Expr && rhs.head === :call && rhs.args[1] === :positive
        length(rhs.args) == 2 || error(
            "@ppl: `positive(dist(…))` takes exactly one distribution argument, " *
            "got `$(rhs)`.")
        (head, call) = _dist_call(rhs.args[2])
        return (head, call, :positive)
    end
    (head, call) = _dist_call(rhs)
    (head, call, nothing)
end

function _dist_call(rhs)
    (rhs isa Expr && rhs.head === :call && rhs.args[1] isa Symbol) ||
        error("@ppl: expected a distribution call, got `$(rhs)`.")
    any(a -> a isa Expr && a.head in (:parameters, :kw), @view rhs.args[2:end]) &&
        error("@ppl: distribution keywords are not supported; constrain support " *
              "with the `positive(dist(…))` or `stan_positive(dist(…))` " *
              "combinator.")
    (rhs.args[1], rhs)
end

"""
    _parse(def) -> (name, dataargs, params, obs, passthrough)

Parse `@ppl name(dataargs...) = begin body end` into its PPL AST: the model
name, the declared data arguments, the ordered scalar parameters, the
observation statements, and any deterministic pass-through assignments.
"""
function _parse(def)
    (def isa Expr && def.head === :(=) && def.args[1] isa Expr &&
        def.args[1].head === :call) ||
        error("@ppl expects `name(args...) = begin … end`, got $(def)")
    call = def.args[1]
    name = call.args[1]::Symbol
    dataargs = call.args[2:end]
    datanames = Symbol[_arg_name(a) for a in dataargs]
    body = def.args[2]
    (body isa Expr && body.head === :block) ||
        error("@ppl model body must be a `begin … end` block")

    params = _Param[]
    obs = _Obs[]
    passthrough = Any[]
    seen = Set{Symbol}()
    for stmt in body.args
        _is_line(stmt) && continue
        if stmt isa Expr && stmt.head === :call && stmt.args[1] === :~
            (lname, kind, lsize) = _parse_lhs(stmt.args[2])
            (dist, dist_call, constraint) = _parse_dist(stmt.args[3])
            if lname in datanames
                (kind === :scalar && constraint === nothing) ||
                    error("@ppl: observation `$(lname)` cannot carry a type/size/" *
                          "constraint annotation")
                push!(obs, _Obs(lname, dist_call))
            else
                lname in seen && error("@ppl: parameter $(lname) declared twice")
                push!(seen, lname)
                if dist in _DISCRETE
                    # Discrete latent (Gibbs-only; no unconstrained coordinate).
                    # Scalar (`z ~ bernoulli(…)`) or vector
                    # (`z::vector[p] ~ bernoulli(…)`, an SSVS inclusion-indicator
                    # block); the prior is `dist.logpdf` (scalar) or its summed
                    # per-element `plate` (vector).
                    constraint === nothing || error(
                        "@ppl: discrete latent `$(lname) ~ $(dist)(…)` cannot carry a " *
                        "support constraint.")
                    dsize = kind === :vector ? lsize : nothing
                    push!(params, _Param(lname, dist_call, :discrete, dsize,
                                         false, true, false, false))
                    continue
                end
                if dist === :flat
                    # Improper / flat prior (Stan's "no prior statement"): the
                    # latent is declared — it takes an unconstrained coordinate,
                    # its support transform, and the transform's log-Jacobian —
                    # but contributes 0 to `:prior`. `flat()` is real support;
                    # `positive(flat())` gives positive support (log transform +
                    # Jacobian, flat on the CONSTRAINED scale, matching Stan's
                    # `real<lower=0>` with no prior statement). PROVISIONAL
                    # spelling (decision `1uczi8y`, "do whatever for now, mark
                    # provisional"), parallel to the `positive(dist(…))` combinator.
                    isempty(_call_args(dist_call)) || error(
                        "@ppl: `flat()` takes no arguments, got `$(dist_call)`.")
                    effective = constraint === nothing ? :real :
                                constraint === :stan_positive ? :positive :
                                constraint
                    effective in (:real, :positive) || error(
                        "@ppl: a `$(constraint)` constraint on `flat()` is not " *
                        "supported; use `flat()` (real support) or `positive(flat())` " *
                        "(positive support).")
                    fsize = kind === :vector ? lsize : nothing
                    (fsize === nothing || effective === :real) || error(
                        "@ppl (first cut): only real-support vector parameters are " *
                        "supported yet (`$(lname)::vector[…]`).")
                    push!(params, _Param(lname, dist_call, effective, fsize,
                                         false, false, true, false))
                    continue
                end
                haskey(_SUPPORT, dist) || error(
                    "@ppl (first cut): parameter $(lname) ~ $(dist)(…) — supported " *
                    "continuous parameter distributions are " *
                    "$(sort(collect(keys(_SUPPORT)))); discrete latents are " *
                    "$(sort(collect(_DISCRETE))); other families are a follow-up increment.")
                natural = _SUPPORT[dist]
                effective = constraint === :stan_positive ? :positive :
                            constraint === nothing ? natural : constraint
                truncate = false
                if constraint !== nothing
                    if effective === natural
                        # redundant (e.g. `lower=0` on a naturally-positive family)
                    elseif effective === :positive && natural === :real
                        truncate = true   # half distribution (lower-truncated at 0)
                    else
                        error("@ppl (first cut): a `$(constraint)` constraint on a " *
                              "$(natural)-support `$(dist)` is not supported yet.")
                    end
                end
                size = kind === :vector ? lsize : nothing
                (size === nothing || effective === :real) || error(
                    "@ppl (first cut): only real-support vector parameters are " *
                    "supported yet (`$(lname)::vector[…]`).")
                stan_half = constraint === :stan_positive
                push!(params, _Param(lname, dist_call, effective, size,
                                     truncate, false, false, stan_half))
            end
        elseif stmt isa Expr && stmt.head === :(=)
            push!(passthrough, stmt)
        else
            error("@ppl: unsupported statement $(stmt); use `lhs ~ dist(…)`, " *
                  "`lhs = expr`, inside a model body.")
        end
    end
    isempty(params) && error("@ppl: model declares no parameters")
    isempty(obs) && error("@ppl (first cut): posterior-mode model needs at least " *
                          "one observation (`<data> ~ dist(…)`).")
    (name, dataargs, params, obs, passthrough)
end

# Collect, in first-use order, the model symbols (parameters / data / earlier
# deterministic bindings) an expression references — the atomic values that must
# be threaded into a plate cell so the body computes per element.
function _collect_refs!(refs::Vector{Symbol}, ex, modelsyms::Set{Symbol})
    if ex isa Symbol
        (ex in modelsyms && !(ex in refs)) && push!(refs, ex)
    elseif ex isa Expr
        for a in ex.args
            _collect_refs!(refs, a, modelsyms)
        end
    end
    refs
end

# Replace each model symbol in `ex` with its per-cell do-variable.
_subst(ex::Symbol, sub) = get(sub, ex, ex)
_subst(ex::Expr, sub) = Expr(ex.head, (_subst(a, sub) for a in ex.args)...)
_subst(ex, sub) = ex

"""
Lower one observation `data ~ dist(argexprs...)` into an authored `plate`
producing its pointwise vector. The observed data plus every atomic model value
the distribution arguments reference are passed as plate positional inputs
(Julia broadcast handles scalar-vs-array), and the argument EXPRESSIONS are
rebuilt per cell over the sliced do-variables — so a linear predictor such as
`alpha + beta * x` is computed element-wise, never as whole-vector arithmetic.

The do-block parameters are plain (non-gensym) names local to the block, and the
body block carries a `LineNumberNode`: `@kernel`'s plate expander types the cell
result from the parsed-source block shape, so a raw `Expr(:block, body)` (no
LNN) would leave the cell `:__return__` typed `Any` and mismatch the nested
endpoint's `Float64` output.
"""
function _obs_plate(o::_Obs, modelsyms::Set{Symbol})
    dist = _call_head(o.dist)
    distargs = _call_args(o.dist)
    refs = Symbol[]
    for a in distargs
        _collect_refs!(refs, a, modelsyms)
    end
    plate_inputs = Any[o.data; refs]
    dovars = [Symbol(:_ppl_c, i) for i in eachindex(plate_inputs)]
    obsvar = dovars[1]
    sub = Dict{Symbol,Symbol}(refs[i] => dovars[i + 1] for i in eachindex(refs))
    cell_args = [_subst(a, sub) for a in distargs]
    body = :( $(dist)($(cell_args...)).logpdf($(obsvar)) )
    plate_call = Expr(:call, :plate, plate_inputs...)
    lambda = Expr(:(->), Expr(:tuple, dovars...),
                  Expr(:block, LineNumberNode(0, Symbol("@ppl")), body))
    Expr(:do, plate_call, lambda)
end

function _lower(name, dataargs, params, obs, passthrough)
    stmts = Any[]

    # Atomic model symbols an observation cell may reference: parameters, data
    # arguments, and deterministic pass-through bindings.
    modelsyms = Set{Symbol}()
    for p in params
        push!(modelsyms, p.name)
    end
    for a in dataargs
        push!(modelsyms, _arg_name(a))
    end
    for s in passthrough
        (s isa Expr && s.head === :(=) && s.args[1] isa Symbol) &&
            push!(modelsyms, s.args[1])
    end

    # 1. Packed-unconstrained split + per-parameter constrained transform.
    #    Each parameter takes ONE packed coordinate: its UNCONSTRAINED value.
    #    `sum(view(…))` keeps the evaluator allocation-free.
    #    Real → identity; positive → log/exp; unit → logit/logistic. BOTH
    #    transform directions are authored (forward from the unconstrained
    #    coordinate, inverse from the constrained value) so HAVE authority routes
    #    a packed, a named-latent, or a `parameters` query without recomputation
    #    or a `log(exp(x))` round trip. Only the generated alternatives get
    #    `@recipe`. User assignments below retain the ordinary kernel checks.
    jac_terms = Any[]
    off = 0  # running packed offset BEFORE the current parameter
    for p in params
        p.discrete && continue      # discrete latent: no coordinate / transform
        lo = _offset_add(off, 1)
        if p.size !== nothing
            # Real-support vector parameter (identity transform): one packed
            # slice of `size` coordinates.
            hi = _offset_add(off, p.size)
            push!(stmts, :( $(p.name)::AbstractVector{Float64} =
                view(unconstrained, $(lo):$(hi)) ))
            off = hi
            continue
        end
        coord = :( sum(view(unconstrained, $(lo):$(lo))) )
        if p.support === :real
            push!(stmts, :( $(p.name)::Float64 = $(coord) ))
        elseif p.support === :positive
            u = Symbol(:_ppl_log_, p.name)
            push!(stmts, :( $(u)::Float64 = $(coord) ))
            push!(stmts, :( $(p.name)::Float64 = exp($(u)) ))
            push!(stmts, :( @recipe $(u)::Float64 = log($(p.name)) ))
            push!(jac_terms, u)
        elseif p.support === :unit
            u = Symbol(:_ppl_logit_, p.name)
            push!(stmts, :( $(u)::Float64 = $(coord) ))
            push!(stmts, :( $(p.name)::Float64 = 1 / (1 + exp(-$(u))) ))
            push!(stmts, :( @recipe $(u)::Float64 = log($(p.name)) - log1p(-$(p.name)) ))
            push!(jac_terms, :( log($(p.name)) + log1p(-$(p.name)) ))
        else
            error("@ppl: unhandled parameter support $(p.support)")
        end
        off = _offset_add(off, 1)
    end

    # 2. Deterministic pass-through assignments (transforms/covariate prep).
    append!(stmts, passthrough)

    # 3. Constrained parameters (two producers: constrain-only, and joint with
    #    the log-Jacobian so a params+Jacobian query shares the transform), the
    #    log-Jacobian, and the named-latent inverse edges.
    pnames = [p.name for p in params]
    jac_expr = isempty(jac_terms) ? :(0.0) :
               foldl((a, b) -> :( $a + $b ), jac_terms)
    push!(stmts, :( parameters = (; $(pnames...)) ))
    push!(stmts, :( log_jacobian::Float64 = $(jac_expr) ))
    push!(stmts, :( @recipe (parameters, log_jacobian::Float64) =
        ((; $(pnames...)), $(jac_expr)) ))
    # Named-latent inverse edges reconstruct each CONTINUOUS parameter from the
    # `parameters` NamedTuple (so a named-latent HAVE boundary routes without the
    # unconstrained coordinate). Discrete latents are direct HAVE ports (signature
    # args), so they need no inverse edge.
    _pann(p) = p.size === nothing ? :( $(p.name)::Float64 ) :
               :( $(p.name)::AbstractVector{Float64} )
    cont_params = [p for p in params if !p.discrete]
    if !isempty(cont_params)
        inv_lhs = Expr(:tuple, (_pann(p) for p in cont_params)...)
        inv_rhs = Expr(:tuple, (:( parameters.$(p.name) ) for p in cont_params)...)
        push!(stmts, :( @recipe $inv_lhs = $inv_rhs ))
    end

    # 4. Prior: sum of each parameter's log density on its constrained value.
    #    A scalar contributes `dist.logpdf(p)`; a vector contributes the summed
    #    per-element prior over an authored `plate` (same cell lowering as an
    #    observation, with the parameter itself in the sliced position). The plate
    #    is bound to its own variable first — a constructed-endpoint plate must be
    #    a whole recipe RHS, not a sub-expression of `sum(…)`.
    # A proper truncated (half) prior renormalizes by -log(1 - cdf(0)); a
    # `stan_positive` half keeps Stan's bare lower-bound kernel and adds no
    # normalization. The truncation point 0 must reach the `.cdf` endpoint as a
    # NAMED caller port (an endpoint's explicit argument cannot be a bare
    # literal), so bind it once.
    if any(p -> p.truncate, params)
        push!(stmts, :( _ppl_zero::Float64 = 0.0 ))
    end
    prior_terms = Any[]
    for p in params
        p.improper && continue      # flat/improper prior: 0 contribution to :prior
        if p.size === nothing
            term = :( $(p.dist).logpdf($(p.name)) )
            if p.truncate && !p.stan_half
                # Half distribution (lower-truncated at 0): renormalize by
                # -log P(X > 0) = -log(1 - cdf(0)). For a symmetric-at-0 family
                # this is +log(2), matching the hand-written half-Normal /
                # half-Cauchy examples; the cdf form also covers non-symmetric
                # lower-truncation.
                term = :( $(term) - log(1 - $(p.dist).cdf(_ppl_zero)) )
            end
            push!(prior_terms, term)
        else
            pv = Symbol(:_ppl_prior_, p.name)
            push!(stmts, :( $(pv) = $(_obs_plate(_Obs(p.name, p.dist), modelsyms)) ))
            push!(prior_terms, :( sum($(pv)) ))
        end
    end
    prior_expr = isempty(prior_terms) ? :(0.0) :
                 length(prior_terms) == 1 ? prior_terms[1] :
                 foldl((a, b) -> :( $a + $b ), prior_terms)
    push!(stmts, :( prior::Float64 = $(prior_expr) ))

    # 5. Pointwise + fused likelihood over the observation stream(s).
    if length(obs) == 1
        push!(stmts, :( pointwise = $(_obs_plate(obs[1], modelsyms)) ))
        push!(stmts, :( likelihood::Float64 = sum(pointwise) ))
    else
        # Multiple streams: name each pointwise vector, sum each, add up.
        per = Symbol[]
        for (k, o) in enumerate(obs)
            pv = Symbol(:pointwise_, k)
            push!(per, pv)
            push!(stmts, :( $(pv) = $(_obs_plate(o, modelsyms)) ))
        end
        push!(stmts, :( pointwise = ($(per...),) ))
        like_terms = [ :( sum($(pv)) ) for pv in per ]
        like_expr = foldl((a, b) -> :( $a + $b ), like_terms)
        push!(stmts, :( likelihood::Float64 = $(like_expr) ))
    end

    # 6. The canonical workflow density nodes.
    push!(stmts, :( unconstrained_prior::Float64 = prior + log_jacobian ))
    push!(stmts, :( constrained_logdensity::Float64 = prior + likelihood ))
    push!(stmts, :( posterior::Float64 = prior + likelihood + log_jacobian ))
    push!(stmts, :( return posterior ))

    # Discrete latents are their own HAVE ports (Int-valued), appended to the
    # signature after the data arguments — provided directly by the Gibbs sampler,
    # never derived from `unconstrained`.
    discreteargs = Any[]
    for p in params
        p.discrete || continue
        elty = _DISCRETE_TYPE[_call_head(p.dist)]
        ty = p.size === nothing ? elty : :( AbstractVector{$(elty)} )
        push!(discreteargs, :( $(p.name)::$(ty) ))
    end
    sig = Expr(:call, name, :( unconstrained::Vector{Float64} ), dataargs...,
               discreteargs...)
    Expr(:(=), sig, Expr(:block, stmts...))
end

# Build the expression that constructs the runtime `PPLModelInfo` descriptor.
# Distribution arguments are embedded as their SOURCE AST via `QuoteNode` (so a
# literal `2.0` evaluates to `2.0`, a `:mu` to the symbol, an `alpha + beta * x`
# to the Expr) — the Gibbs conjugacy detector inspects that AST. The struct
# types are spliced as VALUES so they resolve to `PPLMacro`'s types regardless
# of the escaped use-site scope.
function _descriptor_expr(params, obs)
    pexprs = Any[]
    for p in params
        args = Expr(:ref, :Any, (QuoteNode(a) for a in _call_args(p.dist))...)
        push!(pexprs, Expr(:call, ParamInfo, QuoteNode(p.name),
                           QuoteNode(_call_head(p.dist)), args,
                           QuoteNode(p.support), p.size !== nothing))
    end
    oexprs = Any[]
    for o in obs
        args = Expr(:ref, :Any, (QuoteNode(a) for a in _call_args(o.dist))...)
        push!(oexprs, Expr(:call, ObsInfo, QuoteNode(o.data),
                           QuoteNode(_call_head(o.dist)), args))
    end
    Expr(:call, PPLModelInfo,
         Expr(:vect, pexprs...),
         Expr(:vect, oexprs...))
end

"""
    @ppl name(data...) = begin … end

Declare an sb-like PPL model and lower it to a ReactiveKernels `KernelSpec`
exposing the canonical PPL workflow nodes. See the module docstring for the
first-cut scope. The distribution objects used in the body (`normal`, …) and
`ReactiveKernels` must be in scope at the use site, exactly as the hand-authored
PPL examples require.

Besides binding `name` to the model, `@ppl` registers an experimental structure
descriptor (`PPLMacro.model_info(name)`) the PPL Gibbs layer reads for automatic
conjugacy detection — an internal introspection surface, not part of the model
syntax.
"""
macro ppl(def)
    (name, dataargs, params, obs, passthrough) = _parse(def)
    kernel_def = _lower(name, dataargs, params, obs, passthrough)
    kexpr = Expr(:macrocall, Symbol("@kernel"), __source__, kernel_def)
    info_expr = _descriptor_expr(params, obs)
    esc(quote
        $(kexpr)
        $(_register_model_info!)($(name), $(info_expr))
    end)
end

end # module PPLMacro
