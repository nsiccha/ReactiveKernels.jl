# Emitter → thin-layer input contract (slice 1).
#
# Agreed text: contract v1+v2, the link-triple pin, positional-args +
# scalar-assignments micro-pins, and the ref-index pin (see contract leaf
# 2026-09-17T23-42-44-576-14qsrik comments), plus contract v3 (vector
# assignments: in-graph derived columns, 2026-09-18). This file is normative
# for the thin side; the BRM emitter mirrors admission emitter-side with
# BRM-side attribution (R8), and this validation stays as loud defense in
# depth.

"""
    ContractValidationError <: Exception

Thrown by [`validate_plan`](@ref) when a structural plan violates the
slice-1 input contract. Loud, never silent: every message names the
offending node label for BRM-side attribution.
"""
struct ContractValidationError <: Exception
    message::String
    ContractValidationError(message::AbstractString) =
        new(_author_names(message))
end
Base.showerror(io::IO, e::ContractValidationError) =
    print(io, "ContractValidationError: ", e.message)

"""Reference to a raw data column: a key into `StructuralPlan.columns`."""
const ColumnRef = Symbol
"""Reference to a sampled parameter or scalar assignment by name."""
const ParamName = Symbol

"""Bound data values: numbers and arrays of any shape. Elementwise
observations broadcast over their operands' Julia axes; singleton axes
stretch and incompatible dimensions fail. Structured operations such as
design-matrix products, schedule slices and level tables retain their own
shape requirements. Model-level values have no observation axis."""
const ColumnData = Union{AbstractArray,Number}
# What a caller may pass at every entry point (the model call, `@rkppl data`,
# `merge` pins, `bind_data`): anything `ColumnData` holds.
const _SuppliedColumn = ColumnData

# Row count of a bound value read per observation: length for vectors, row
# count for matrices. Numbers and higher-dimensional arrays carry no
# observation axis.
_column_nrows(col::AbstractVector) = length(col)
_column_nrows(col::AbstractMatrix) = size(col, 1)

"""Normalize caller-supplied data values to the plan's value table (numbers
and arrays — anything else fails closed here, not in a converter)."""
function _checked_columns(columns::AbstractDict{Symbol})
    out = sizehint!(Dict{Symbol,ColumnData}(), length(columns))
    for (k, v) in columns
        v isa _SuppliedColumn ||
            _fail(:plan, "data value $k must be a number or an array, got " *
                         "$(summary(v))")
        out[k] = v
    end
    return out
end

# ── Scalar data values ─────────────────────────────────────────────────
# A data name whose value is a number has no observation axis: it lowers
# as the model-level definition `s = _bound_value(_rkppl_value_s)` (see
# `lower_rkppl`), a data-only call that `bind_data` evaluates once, so the
# kernel takes the number as a typed scalar argument — exactly as a
# definition `s = 2.0` would read, except the value binds at the call.
_bound_value(x) = x
_bound_array_value(x::AbstractArray) = x
_bound_value_input(name::Symbol) = Symbol("_rkppl_value_", name)
# A latent plate iterating a value (not bound data) selects its prior
# inputs at `1:n`, where `n` is the latent's own cell count. Binding
# supplies `n` under this internal input (`_bind_plate_extents!`).
_plate_extent_input(name::Symbol) = Symbol("_rkppl_cells_", name)
# A latent plate over `1:N` whose count is read from data keeps the authored
# range: binding evaluates it (`_plate_rows`) and the program reads it
# (`_plate_rows_read`). The count is never written into the program.
_plate_count_range(range) = Meta.isexpr(range, :call, 3) && range.args[1] === :(:)
# Messages name a data value as its author wrote it, never its internal
# input (`ReactiveKernelsPPL._bound_value(_rkppl_value_s)` reads `s`).
_author_names(msg::AbstractString) = replace(String(msg),
    r"(?:ReactiveKernelsPPL\.)?_bound_value\(_rkppl_value_([\p{L}\p{N}_!]+)\)" => s"\1",
    r"_rkppl_value_([\p{L}\p{N}_!]+)" => s"\1")
_is_bound_value_call(ex) = ex isa Expr && ex.head === :call &&
    length(ex.args) == 2 && ex.args[1] in
        (GlobalRef(@__MODULE__, :_bound_value), GlobalRef(@__MODULE__, :_bound_array_value))

# ── One distribution, number arguments ─────────────────────────────────
# Under `.~` an undotted constructor is one distribution, as in Julia, and
# every element is drawn from or observed under it (`x[1:n] .~ Normal(m, s)`,
# `y .~ Normal(m, s)`); its arguments are numbers. Lowering refuses an
# argument it shapes as an array and records the data an argument reads
# (`StructuralPlan.number_arguments`), which every binding checks. An
# argument holding a value only Julia shapes (a module call's result) reads
# through this call instead, where the graph computes it: a number passes
# unchanged and anything else raises `refusal`, the message lowering wrote
# for the statement, which names the dotted constructor.
_one_distribution_argument(x::Number, refusal::Symbol) = x
@noinline _one_distribution_argument(x, refusal::Symbol) = throw(
    ContractValidationError(string(refusal, " (it is ", summary(x), ")")))
# Julia's truncation/censoring endpoints may be `nothing`. Keep that value
# when evaluating the authored constructor; internal support metadata uses
# the corresponding open endpoint instead.
_one_distribution_keyword_bound(x, refusal::Symbol) =
    x === nothing ? nothing : _one_distribution_argument(x, refusal)
_open_distribution_bound(x, side::Symbol) =
    x === nothing ? (side === :lower ? -Inf : Inf) : x
_is_bound_array_value_call(ex) = ex isa Expr && ex.head === :call &&
    length(ex.args) == 2 && ex.args[1] == GlobalRef(@__MODULE__, :_bound_array_value)

"""Fetch a bound column that must be a VECTOR (every per-observation role —
response, term, weights, trials, scales, bounds, grouping, axes, slices —
never reads a matrix; those fail closed here)."""
function _vector_column(columns::AbstractDict{Symbol}, name::Symbol,
        label::Symbol, what::AbstractString)
    col = columns[name]
    col isa AbstractVector ||
        _fail(label, "$what `$name` must be a vector column, got " *
              "$(summary(col)) (matrix columns bind whole-design :data — " *
              "no $what reads one)")
    return col
end

# Elementwise observation operands retain their Julia axes. Structured
# readers (schedule slices, level tables, and design columns) still use
# `_vector_column` where their operation requires a vector.
function _observation_column(columns::AbstractDict{Symbol}, name::Symbol,
        label::Symbol, what::AbstractString)
    col = columns[name]
    col isa AbstractArray ||
        _fail(label, "$what `$name` must be an array, got $(summary(col))")
    return col
end

"""Slice-1 likelihood families (D3 narrow slice), plus the leveled slice-2
families (categorical / ordinal / multinomial): reference-coded
multi-logit categorical, cumulative-logit ordinal with ordered cutpoints,
general typed ordinal (2 structures × 3 links), shared-simplex multinomial
over a count matrix, plain categorical over simplex probabilities, the
joint correlated-outcomes family (per-row MvNormal over a Cholesky factor),
and the finite-mixture family (per-row log-sum-exp over K same-family
univariate components, SB `MixtureModel` mirror)."""
@enum LikelihoodFamily::UInt8 begin
    GaussianFam
    BernoulliLogitFam
    PoissonLogFam
    BinomialLogitFam
    NegativeBinomial2Fam
    GammaLogFam
    BernoulliProbitFam
    BernoulliCloglogFam
    BinomialProbitFam
    BinomialCloglogFam
    BinomialProbFam
    BetaLogitFam
    CategoricalLogitFam
    OrderedLogisticFam
    OrdinalFam
    MultinomialFam
    CategoricalFam
    MvNormalCholeskyFam
    CensoredAddpropnormalFam
    MixtureFam
    StudentTFam
    HurdlePoissonFam
    ZeroInflatedPoissonFam
    InverseGaussianFam
    BetaBinomial2Fam
    VonMisesFam
    NegativeBinomialFam
    ExponentialLogFam
    LogNormalFam
    WeibullFam
    ZeroInflatedBinomialFam
    GammaValueFam
    WeibullValueFam
    CauchyFam
    BetaShapeFam
end

# A location-scale observation carries the RK law it calls. Keep the public
# enum identities already used by structural-plan callers.
struct _LocationScaleFamily
    binding::GlobalRef
    ports::Tuple{Vararg{Symbol}}
end
const _ResponseFamily = Union{LikelihoodFamily,_LocationScaleFamily}

"""
    observation_logdensity_split(law, ::Type{T}) -> Bool

Whether the location-scale law's `logpdf(y)` can be summed as separate
`logkernel(y)` and `lognormalizer(y)` plates for unweighted observations of
element type `T`. The normalizer must require only the observation and be
safe to evaluate even on rows with invalid live parameters. Laws opt in for
the observation types on which their split has those properties.
"""
observation_logdensity_split(law, ::Type) = false
function observation_logdensity_split(law::typeof(DistributionKernelSources.lognormal),
        ::Type{T}) where {T<:Union{Base.IEEEFloat,Base.BitInteger,Bool,BigFloat,BigInt}}
    # Its guarded observation logarithm is defined independently of the scale.
    return law === DistributionKernelSources.lognormal
end

const _LOCATION_SCALE_ENUMS = (normal = GaussianFam, lognormal = LogNormalFam,
    student_t = StudentTFam, cauchy = CauchyFam)

function _location_scale_law(ref::GlobalRef)
    law = getglobal(ref.mod, ref.name)
    applicable(ReactiveKernels.kernel_endpoint_names, law) || return nothing
    :logpdf in ReactiveKernels.kernel_endpoint_names(law) || return nothing
    ports = Tuple(ReactiveKernels.kernel_spec(law).have_names)::Tuple{Vararg{Symbol}}
    :location in ports && :scale in ports || return nothing
    # The plate calls logpdf with one observation. A factory still waiting
    # for a kernel (e.g. the standard law of location_scale) cannot do so.
    skeleton = ReactiveKernels._kernel_object_skeleton(law)
    templates = ReactiveKernels._kernel_endpoint_templates(skeleton)
    length(Dict(templates.method_args)[:logpdf]) == 1 || return nothing
    bound = keys(ReactiveKernels._kernel_object_bindings(law))
    all(in(bound), templates.binding_names) || return nothing
    return _LocationScaleFamily(ref, ports)
end

const _LOCATION_SCALE_LAWS = let laws = Dict{Symbol,_LocationScaleFamily}()
    for name in names(DistributionKernelSources)
        law = _location_scale_law(GlobalRef(DistributionKernelSources, name))
        law === nothing || (laws[name] = law)
    end
    laws
end
_location_scale_law(f::_LocationScaleFamily) = f
# Preserve the Student-t IR's existing degrees-of-freedom slot and guard.
# For other laws each argument beyond location and scale is an ordinary value.
function _location_scale_extra_ports(law::_LocationScaleFamily)
    slots = _location_scale_family(law) === StudentTFam ? (:location, :scale, :nu) : (:location, :scale)
    return filter(p -> p ∉ slots, law.ports)
end
const _LOCATION_SCALE_BY_ENUM = Dict(family => _LOCATION_SCALE_LAWS[name]
    for (name, family) in pairs(_LOCATION_SCALE_ENUMS))
_location_scale_law(f::LikelihoodFamily) = get(_LOCATION_SCALE_BY_ENUM, f, nothing)
_location_scale_family(law::_LocationScaleFamily) =
    law.binding.mod === DistributionKernelSources ?
        get(_LOCATION_SCALE_ENUMS, law.binding.name, law) : law

"""Link functions. The enum crosses the boundary; the thin layer owns the
inverse-link numerics (R1 counter).

`LinkFunction` and its values `IdentityLink`, `LogitLink`, `LogLink`,
`ProbitLink` and `CloglogLink` are public but not exported, because
BayesianRegressionModels and GLM.jl export link types with the same names.
Import the ones you name, for example
`using ReactiveKernelsPPL: LinkFunction, LogitLink`, or write them qualified."""
@enum LinkFunction::UInt8 begin
    IdentityLink
    LogitLink
    LogLink
    ProbitLink
    CloglogLink
end

"""Slice-1 predictor term kinds (core set; stretch adds variants later).
`LatentTerm` carries a per-cell latent parameter vector (a [`PlateParameter`](@ref))
as a linear-predictor value (`lp = theta` or an unscaled summand, identity
design) — the random-effects / per-observation-latent location. `ScanSummandTerm` splices a
sequential-recurrence state into the predictor scaled by a sampled scalar
coefficient (`u .* beta`, SB's `ar` latent path with its free `popefs` beta), or
unscaled when its `coef` is `nothing` (`mu = a .+ x`).
"""
@enum TermKind::UInt8 begin
    InterceptTerm
    ContinuousTerm
    FactorTerm
    OffsetTerm
    LatentTerm
    ScanSummandTerm
    MatrixTerm
    ComposedTerm
end

"""
    ResponseEvidence(kind, lower, upper)

Censoring/truncation evidence wrapper on an admitted family (D3 response
evidence). Bounds are real literals or names of data, sampled values and
ordinary definitions (scalar or per observation). For
`:interval_censored` the response itself is the lower endpoint, so `lower`
must be `nothing` and `upper` is required. The interval is open below:
the cell is `log(CDF(upper) - CDF(response))` for `(response, upper]`.
`:censored` is the clamp law (`Y = clamp(X)`): rows at a bound take the
CDF mass (`yv ≤ lower` / `yv ≥ upper`), never the density.
"""
struct ResponseEvidence
    kind::Symbol # :none | :truncated | :censored | :interval_censored
    lower::Union{Nothing,Real,ColumnRef}
    upper::Union{Nothing,Real,ColumnRef}
end

"""
    ScalePredictorRef(predictor, link)

A per-observation auxiliary use, including scale, shape, probability,
Student degrees of freedom and zero inflation. `predictor` names the
[`PredictorSpec`](@ref), whose emitted value is unchanged. `link` belongs
to this use: identity reads the value directly; log, logit, probit and
cloglog apply `exp`, `logistic`, `normcdf` and `cexpexp`, respectively.
Several positions may share the same predictor under different links.
The generator binds each transformed vector once and threads it through
the likelihood plate. A value outside the distribution parameter's
support contributes `-Inf` through a lazy density branch.
"""
struct ScalePredictorRef
    predictor::Symbol
    link::LinkFunction
end

"""
    MixtureComplementWeights(param, param_first)

2-component mixture weights from one `:unit`-support sampled parameter
(`[s, 1-s]` when `param_first`, `[1-s, s]` otherwise): the collapsed
Beta-weight shape. The complement sums to 1 by construction, so no
simplex validation applies; the generator threads the constrained
scalar and logs each arm directly.
"""
struct MixtureComplementWeights
    param::Symbol
    param_first::Bool
end

# An ordinary broadcast operand holding one probability vector per cell.
# A Symbol in mixture_weights continues to mean one shared simplex.
struct MixtureWeightRows
    name::Symbol
end

# A computed probability vector read whole by every observation via Ref.
struct MixtureWeightValue
    name::Symbol
end

"""
    TrialsValue(name)

Binomial-family trial counts read from the model rather than from data:
`name` is an integer parameter (a count such as `N ~ Poisson(lam)`, one
integer per observation from a declared array or a `@plate` cell), or a
definition computed from integer state. Its values travel with the integer
state of each evaluation, so binding checks no support against them; the
density's own support guard gives `-Inf` where an observed count exceeds its
trials, as `Distributions.Binomial` does.
"""
struct TrialsValue
    name::Symbol
end

# A broadcast argument containing one data vector per observation. A Symbol
# in LikelihoodSpec.thresholds instead denotes one shared threshold vector.
struct ThresholdRows
    name::Symbol
end
_threshold_name(name::Symbol) = name
_threshold_name(rows::ThresholdRows) = rows.name

"""
    LikelihoodSpec(family, link, response, predictor, scale, weights, evidence, label[, trials[, range]])

One independent response. `scale` is the response's auxiliary —
Gaussian sigma, NB2 dispersion phi, Gamma shape alpha, hurdle p_zero,
InverseGaussian shape lambda, BetaBinomial2 precision phi, VonMises
concentration kappa, NB1 success probability p, LogNormal scale sigma,
Weibull shape k — either scalar (parameter, assignment, folded
literal, or a raw per-observation data column) or a
[`ScalePredictorRef`](@ref). The latter includes LogNormal sigma and
Weibull k. Probability auxiliaries (hurdle p_zero and NB1 p) take values
in [0, 1]; other scale/shape auxiliaries take positive values. The link
need not guarantee support: the density checks the evaluated value.
(One slot covers every admitted family; a two-auxiliary family such as
Beta needs a new field — noted, not built.) `nu` is the StudentT
degrees of freedom, `nothing` otherwise: a sampled parameter/assignment
name, a bound data name, a finite-positive literal, or a
[`ScalePredictorRef`](@ref)
(predictor-fed per-observation nu — the scale-slot mechanism, with its
own `_ppl_sc_<label>_nu` node so scale and nu predictors coexist).
`zi` is the ZIP/ZIB zero-inflation probability and accepts the same value
forms. Fixed `nu` data must be finite positive reals; fixed `zi` data must
be finite reals in [0, 1]. A value is fixed when it reads no sampled name, as a
column, a computed argument or a definition, and binding checks the rows the
response observes. Model-valued inputs use the lazy density guard.
`weights` is a
frequency/power-objective column (D1); analytic/precision weights fail
closed emitter-side. `trials` is the Binomial, BetaBinomial2 or
ZeroInflatedBinomial trial count (Int column or Int literal, or a
[`TrialsValue`](@ref) naming integer model state), `nothing` otherwise.
`range` carries a literal
`y[1:N]` range, or the indexed response expression for `eachindex`, `axes`
and `:` selections, including positive literal trailing indices.
`nothing` means the whole column. Authored ranges and indexed expressions
select exactly the stated response cells, including an empty selection.
An explicit indexed observation loop also selects its row operands before
evaluating the retained cell; a top-level slice uses ordinary broadcasting.

Leveled families (categorical / ordinal / multinomial) use the trailing
fields, built with keywords (`n_levels=`, `thresholds=`,
`extra_predictors=`, `count_columns=`, `ordinal_structure=`,
`discrimination=`, `threshold_columns=`); every other family leaves them
at their defaults:

- `n_levels`: category count K (`nothing` = infer at bind: from the
  response column for OrderedLogistic/Ordinal/Categorical, structurally
  — 1 + predictor count — for CategoricalLogit, structurally — column
  count — for Multinomial). A CategoricalLogit over `logit_slices` keeps
  `nothing`: its K is the slice length + 1 at run time.
- `thresholds`: shared ordered/vector parameter ([`VectorParameter`](@ref)),
  shared data vector, or `ThresholdRows` for vectors broadcast per observation
  for OrderedLogistic/Ordinal; `nothing` otherwise.
- `extra_predictors`: For a location-scale law, values of its additional
  constructor ports (after accounting for location, scale and nu), in their
  declared order. For CategoricalLogit, non-reference predictors after
  `predictor` (class order 2..K is `[predictor; extra_predictors...]`,
  K−1 total); empty otherwise.
- `logit_slices`: `:rows` or `:cols` for a CategoricalLogit response
  over the slices of one logit matrix (`y .~ CategoricalLogit.(eachrow(E))`
  or `eachcol(E)`), `nothing` otherwise. `predictor` then names the matrix
  value `E`, which the response reads whole: no
  [`PredictorSpec`](@ref), no `extra_predictors`, and no `n_levels`. Each
  slice holds observation `i`'s K−1 non-reference logits, with class 1 the
  zero reference, so K is the slice length + 1 at run time.
- `count_columns`: Multinomial count columns after `response`
  (category order 1..K is `[response; count_columns...]`); empty
  otherwise.
- `ordinal_structure`: `:cumulative`/`:stopping` for OrdinalFam,
  `nothing` otherwise.
- `discrimination`: OrdinalFam positive latent scale
  (`nothing` = 1.0), `nothing` otherwise: a positive Real literal, a
  finite-positive data column, a legacy predictor name, or a `ScalePredictorRef`
  whose link belongs to this discrimination use.
  Modeled values have finite-positive support checked by a lazy likelihood guard.
- `threshold_columns`: OrdinalFam per-threshold design columns
  (StoppingRatio only), empty otherwise.
- `threshold_coefs`: the (K−1)×p threshold-coefficient matrix packed as a
  `:vector_normal` [`VectorParameter`](@ref) (required exactly when
  `threshold_columns` is non-empty), `nothing` otherwise. Stage-major:
  stage j occupies entries `(j−1)*p+1 .. j*p`.
- `threshold_effects`: an ordinary N×(K−1) matrix value for stopping-ratio
  responses, subtracted from `thresholds[j] - eta[i]` before discrimination.
  It replaces, and cannot accompany, the legacy threshold design fields.

Multinomial/Categorical responses name their shared-simplex
[`VectorParameter`](@ref) in `predictor` (no linear predictor — the
scan-state precedent). A Gaussian-identity response may likewise name a
[`PlateParameter`](@ref) in `predictor`: a latent-mean observation
(`x_obs ~ Normal(x_true, sd)` with scalar constant `sd` — the SB `me`
mirror).


Joint correlated-outcomes responses (`MvNormalCholeskyFam`,
`eachrow(hcat(y1, …, yK)) .~ MvNormalCholesky.(eachrow(hcat(mu1, …, muK)), Ref(L))`)
use the trailing joint fields, built with keywords (`extra_responses=`, `factor_scales=`,
`factor_corr=`); every other family leaves them at their defaults:

- `extra_responses`: joint outcome columns after `response`
  (outcome order 1..K is `[response; extra_responses...]`, K ≥ 1);
  empty otherwise. Each outcome's mean is an identity-link linear
  predictor: `predictor` for outcome 1, `extra_predictors` (reused
  from the CategoricalLogit shape) for outcomes 2..K.
- `factor_scales`: the joint factor's positive scale vector
  ([`VectorParameter`](@ref), K scales), `nothing` otherwise.
- `factor_corr`: the joint factor's LKJ Cholesky factor
  ([`VectorParameter`](@ref), K×K), `nothing` otherwise.

Joint widths are structural (K = 1 + `length(extra_responses)`):
no `n_levels`, no bind-time size inference — the factor parameters
carry concrete sizes validated against K.

Finite-mixture responses (`MixtureFam`, SB `y ~ MixtureModel(comps, w)`
mirror) carry K same-family univariate components in the trailing
mixture fields, built with keywords; every other family leaves them at
their defaults:

- `mixture_family`: the shared component family (v1: Gaussian/identity,
  Bernoulli-logit, Poisson-log, Binomial-logit, NB2-log, Gamma-log,
  Beta-logit), `nothing` otherwise.
- `mixture_locs`: per-component location uses, length K (K ≥ 1): each a
  predictor name (link-space, inverted per the component link), a sampled
  scalar parameter name, or a numeric literal (both constrained-scale, no
  inversion). Empty otherwise.
- `mixture_scales`: per-component scale uses, length K: each the
  component's `scale`-slot use (`nothing`, parameter/assignment name,
  literal, per-observation column, or [`ScalePredictorRef`](@ref)) —
  required exactly when the component family takes a scale auxiliary.
  Empty otherwise.
- `mixture_weights`: the length-K mixing weights: a literal
  `Vector{Float64}` (finite, nonnegative, sums to 1), a
  shared bound numeric vector, a `:simplex_dirichlet` [`VectorParameter`](@ref) name, or a
  [`MixtureComplementWeights`](@ref) pair (K == 2), or `MixtureWeightRows`
  naming an ordinary value with one probability vector per observation; `nothing`
  otherwise.
- `mixture_trials`: one trial-count column or literal per Binomial component
  when their arguments differ. Empty when `trials` supplies the shared argument.
- `mixture_components`: lowered constructor graphs for heterogeneous full-real
  components. Each carries its own argument list; the legacy family/location/
  scale slots remain empty on this route.

`predictor` is an anchor only (first location predictor, else first
scale predictor, else the weights simplex name, else the first
location/scale parameter name, else the response name); `scale` is `nothing`.
Mixture widths are structural (the number of component graphs or location slots):
no `n_levels`, no bind-time size
inference. Binomial components may have distinct trial counts.
Case-A `mi()` missingness (SB parity, log density only) names its observed-row
index column in the trailing `mi_jobs` field, built with keywords (`mi_jobs=`);
every other response leaves it at `nothing`:

- `mi_jobs`: the `Jobs` column (sorted-ascending unique `Int` row indices,
  a nonempty selection on the response's full observation axis). The
  response, every Multinomial count column and every joint outcome cross
  PACKED (aligned with `Jobs`); they ride the managed-columns exemption.
  Vector predictors and trials gather by full-row `Jobs`; shared probabilities
  and covariance factors stay whole. Only observed rows contribute, with no missing
  response latent (SB keeps `y_mis` in generated quantities here). Scalar
  observation families compose with weights, evidence, ranges and trials.
  A range filters Jobs on the full axis and the same packed outcome positions;
  Case-B downstream merged-response uses fail closed emitter-side.

VonMises responses (`VonMisesFam`, SB `brm_von_mises` mirror) carry the
principal-interval endpoints in the trailing `interval` field, built
with keywords (`interval=`); every other family leaves it at `nothing`:

- `interval`: `nothing` for exact `VonMises` (moving inclusive support
  `[mu - pi, mu + pi]`), or the `(lo, hi)` literal pair for
  `CircularVonMises` (fixed half-open support `[lo, hi)`, finite with
  `lo < hi` and width exactly `2pi` — the BRM `_brm_circular_interval`
  rule). The generator wraps mu into `[lo, hi)` per cell and guards
  `y` to the support, exactly the SB branch structure.
"""
struct LikelihoodSpec
    family::_ResponseFamily
    link::LinkFunction
    response::ColumnRef
    predictor::Symbol
    scale::Union{Nothing,ParamName,Real,ScalePredictorRef}
    weights::Union{Nothing,ColumnRef}
    evidence::ResponseEvidence
    label::Symbol
    trials::Union{Nothing,ColumnRef,Int,TrialsValue}
    range::Union{Nothing,UnitRange{Int},Expr}
    n_levels::Union{Nothing,Int}
    thresholds::Union{Nothing,ParamName,ThresholdRows}
    extra_predictors::Vector{Symbol}
    count_columns::Vector{ColumnRef}
    ordinal_structure::Union{Nothing,Symbol}
    discrimination::Union{Nothing,Real,ColumnRef,ScalePredictorRef}
    threshold_columns::Vector{ColumnRef}
    threshold_coefs::Union{Nothing,ParamName}
    extra_responses::Vector{ColumnRef}
    factor_scales::Union{Nothing,ParamName}
    factor_corr::Union{Nothing,ParamName}
    mixture_family::Union{Nothing,LikelihoodFamily}
    mixture_locs::Vector{Union{Symbol,Real}}
    mixture_scales::Vector{Union{Nothing,Symbol,Real,ScalePredictorRef}}
    mixture_weights::Union{Nothing,Symbol,Vector{Float64},MixtureComplementWeights,MixtureWeightRows,MixtureWeightValue}
    mixture_trials::Vector{Union{ColumnRef,Int,TrialsValue}}
    nu::Union{Nothing,ParamName,Real,ScalePredictorRef}
    zi::Union{Nothing,ParamName,Real,ScalePredictorRef}
    mi_jobs::Union{Nothing,ColumnRef}
    interval::Union{Nothing,Tuple{Union{Real,Symbol},Union{Real,Symbol}}}
    threshold_effects::Union{Nothing,Symbol}
    mixture_components::Vector{NamedTuple}
    logit_slices::Union{Nothing,Symbol}
    joint_outcomes::Union{Nothing,Symbol}
    factor_kind::Union{Nothing,Symbol}
end
# Preserve the all-fields constructors predating joint outcome/factor metadata.
LikelihoodSpec(args::Vararg{Any,34}) = LikelihoodSpec(args..., nothing)
LikelihoodSpec(args::Vararg{Any,33}) = LikelihoodSpec(args..., nothing, nothing)
# Preserve the all-fields constructor predating categorical logit slices.
LikelihoodSpec(args::Vararg{Any,32}) = LikelihoodSpec(args..., nothing)
# Preserve the all-fields constructor predating graph-backed mixture components.
LikelihoodSpec(args::Vararg{Any,31}) = LikelihoodSpec(args..., NamedTuple[])
# Preserve the all-fields constructor predating per-component trials.
LikelihoodSpec(family, link, response, predictor, scale, weights, evidence,
    label, trials, range, n_levels, thresholds, extra_predictors, count_columns,
    ordinal_structure, discrimination, threshold_columns, threshold_coefs,
    extra_responses, factor_scales, factor_corr,
    mixture_family, mixture_locs, mixture_scales, mixture_weights,
    nu, zi, mi_jobs, interval, threshold_effects) =
    LikelihoodSpec(family, link, response, predictor, scale, weights, evidence,
        label, trials, range, n_levels, thresholds, extra_predictors, count_columns,
        ordinal_structure, discrimination, threshold_columns, threshold_coefs,
        extra_responses, factor_scales, factor_corr,
        mixture_family, mixture_locs, mixture_scales, mixture_weights,
        Union{ColumnRef,Int,TrialsValue}[], nu, zi, mi_jobs, interval, threshold_effects)

LikelihoodSpec(family, link, response, predictor, scale, weights, evidence,
    label) =
    LikelihoodSpec(family, link, response, predictor, scale, weights,
        evidence, label, nothing, nothing)
LikelihoodSpec(family, link, response, predictor, scale, weights, evidence,
    label, range) =
    LikelihoodSpec(family, link, response, predictor, scale, weights,
        evidence, label, nothing, range)
# Full positional (pre-leveled 10-arg) with optional leveled keywords:
# existing 10-arg call sites keep working (leveled fields default); new
# leveled call sites pass keywords.
function LikelihoodSpec(family, link, response, predictor, scale, weights,
        evidence, label, trials, range; n_levels::Union{Nothing,Int} = nothing,
        thresholds::Union{Nothing,ParamName,ThresholdRows} = nothing,
        extra_predictors::Vector{Symbol} = Symbol[],
        count_columns::Vector{ColumnRef} = Symbol[],
        ordinal_structure::Union{Nothing,Symbol} = nothing,
        discrimination::Union{Nothing,Real,ColumnRef,ScalePredictorRef} = nothing,
        threshold_columns::Vector{ColumnRef} = Symbol[],
        threshold_coefs::Union{Nothing,ParamName} = nothing,
        extra_responses::Vector{ColumnRef} = Symbol[],
        factor_scales::Union{Nothing,ParamName} = nothing,
        factor_corr::Union{Nothing,ParamName} = nothing,
        mixture_family::Union{Nothing,LikelihoodFamily} = nothing,
        mixture_locs::Vector{Union{Symbol,Real}} = Union{Symbol,Real}[],
        mixture_scales::Vector{Union{Nothing,Symbol,Real,ScalePredictorRef}} =
            Union{Nothing,Symbol,Real,ScalePredictorRef}[],
        mixture_weights::Union{Nothing,Symbol,Vector{Float64},MixtureComplementWeights,MixtureWeightRows,MixtureWeightValue} = nothing,
        mixture_trials::Vector{Union{ColumnRef,Int,TrialsValue}} =
            Union{ColumnRef,Int,TrialsValue}[],
        nu::Union{Nothing,ParamName,Real,ScalePredictorRef} = nothing,
        zi::Union{Nothing,ParamName,Real,ScalePredictorRef} = nothing,
        mi_jobs::Union{Nothing,ColumnRef} = nothing,
        interval::Union{Nothing,Tuple{Union{Real,Symbol},Union{Real,Symbol}}} = nothing,
        threshold_effects::Union{Nothing,Symbol} = nothing,
        mixture_components::Vector{NamedTuple} = NamedTuple[],
        logit_slices::Union{Nothing,Symbol} = nothing,
        joint_outcomes::Union{Nothing,Symbol} = nothing,
        factor_kind::Union{Nothing,Symbol} = nothing)
    return LikelihoodSpec(family, link, response, predictor, scale, weights,
        evidence, label, trials, range, n_levels, thresholds,
        extra_predictors, count_columns, ordinal_structure, discrimination,
        threshold_columns, threshold_coefs, extra_responses, factor_scales,
        factor_corr, mixture_family, mixture_locs,
        mixture_scales, mixture_weights, mixture_trials, nu, zi, mi_jobs, interval,
        threshold_effects, mixture_components, logit_slices, joint_outcomes, factor_kind)
end

# A CategoricalLogit response over the slices of one logit matrix.
_categorical_logit_slices(r::LikelihoodSpec) =
    r.family === CategoricalLogitFam && r.logit_slices !== nothing

# A joint MvNormalCholesky response whose outcomes bind as one matrix
# (`eachrow(Y)`), or whose means also bind/compute as one matrix (`eachrow(M)`).
_joint_matrix_outcomes(r::LikelihoodSpec) =
    r.family === MvNormalCholeskyFam &&
    (r.joint_outcomes === :matrix || r.joint_outcomes === :matrix_means)
_joint_matrix_means(r::LikelihoodSpec) =
    r.family === MvNormalCholeskyFam && r.joint_outcomes === :matrix_means
function _joint_structural_width(r::LikelihoodSpec)
    r.family === MvNormalCholeskyFam || return nothing
    r.joint_outcomes === :matrix_means && return nothing
    r.joint_outcomes === :matrix && return 1 + length(r.extra_predictors)
    return 1 + length(r.extra_responses)
end

_mixture_component_count(r::LikelihoodSpec) = isempty(r.mixture_components) ?
    length(r.mixture_locs) : length(r.mixture_components)

"""
    TermSpec(kind, columns, options, addressee, label)

One additive predictor term: structure only, never materialized designs
(D5a). `addressee` is the prior address (source column or `:Intercept`),
never a per-level label. An optimized ordinary parameter read carries
`parameter` (its declaration name) and `sign` in `options`; its declaration
owns the prior and coordinates. Factor sizing lives in
the plan's [`LevelMap`](@ref)s (full-rank over exactly the mapped
levels; no contrasts, no reference dropping — that machinery was
BRM-specific and is gone). A `ContinuousTerm` may name a per-cell latent
([`PlateParameter`](@ref)) instead of a data column: the latent vector
enters the design with a free coefficient (the SB `me` mirror).
"""
struct TermSpec
    kind::TermKind
    columns::Vector{ColumnRef}
    options::NamedTuple
    addressee::Symbol
    label::Symbol
end

"""One named linear predictor: additive terms over raw columns."""
struct PredictorSpec
    name::Symbol
    link::LinkFunction
    terms::Vector{TermSpec}
    label::Symbol
end

# An affine term reads an ordinary parameter; it never owns that
# parameter's prior, transform, coordinates, or other readers.
_parameter_term(t::TermSpec) = hasproperty(t.options, :parameter)
_term_structure_options(t::TermSpec) = _parameter_term(t) ?
    Base.structdiff(t.options, (parameter=nothing, sign=nothing)) : t.options
_parameter_terms(p::PredictorSpec) = any(_parameter_term, p.terms)
_legacy_predictor(p::PredictorSpec) = PredictorSpec(p.name, p.link,
    TermSpec[t for t in p.terms if !_parameter_term(t)], p.label)
_affine_block_name(p::PredictorSpec) = _parameter_terms(p) ?
    Symbol(:_ppl_affine_coef_, p.name) : block_name(p.name)

"""
    PopulationPrior(predictor, addressee, location, scale)
    PopulationPrior(predictor, addressee, family, location, scale[, nu])

Per-addressee population prior addressed by `(predictor,
column|:Intercept)`. `family` is one of `POPULATION_FAMILIES`
(`:flat` contributes 0.0 — StanBlocks flat-token parity — and ignores
location/scale/nu); `nu` is the StudentT degrees of freedom (`NaN`
otherwise, always a literal). A factor source column address applies
one shared prior across its full-rank level block (one coefficient per
mapped level); a matrix broadcast applies one shared family with
per-element locations/scales. `location`/`scale` are literals or
sampled-hyperparameter names (the centered-hierarchical shape:
validation pins a scalar sampled parameter or scalar assignment for a
location, a positive-support sampled parameter for a scale). The 4-arg
form is Normal. The emitter fills `Normal(0,1)` defaults so coverage is
complete by construction — except factor coefficients, whose broadcast
prior also sizes the block and is therefore required, never defaulted.
"""
struct PopulationPrior
    predictor::Symbol
    addressee::Symbol
    family::Symbol
    location::Union{Real,Symbol}
    scale::Union{Real,Symbol}
    nu::Real
end
PopulationPrior(predictor::Symbol, addressee::Symbol,
    location::Union{Real,Symbol}, scale::Union{Real,Symbol}) =
    PopulationPrior(predictor, addressee, :normal, location, scale, NaN)
PopulationPrior(predictor::Symbol, addressee::Symbol, family::Symbol,
    location::Union{Real,Symbol}, scale::Union{Real,Symbol}) =
    PopulationPrior(predictor, addressee, family, location, scale, NaN)

"""
    SupportOverride

A latent's support override is `nothing` (infer natural support), `:positive`
(a normalized symmetric half at literal-zero location), or
`(:truncated, lo, hi)` (normalized base density on the intersection with its
natural support). `(:restricted, lo, hi)` intersects the support without
renormalizing the original density; `(:restricted_half, lo, hi)` retains a wrapped
HalfNormal/HalfCauchy's original log(2) normalization. Bounds may be literals,
data or sampled expressions.
The older normalized `:interval`, `:upper` and `:lower` representations
remain supported for hand-built plans. Shared by scalar and per-cell priors.
"""
const SupportOverride =
    Union{Nothing,Symbol,Tuple{Symbol,Float64,Float64},Tuple{Symbol,Float64},
        Tuple{Symbol,Symbol},
        Tuple{Symbol,Union{Float64,Symbol,Expr},Union{Float64,Symbol,Expr}}}

# A support override as the layout reads it, after binding folds bound data
# (`_bound_override`): an elementwise array's bound may be an array of numbers,
# one per element.
const BoundOverride = Union{SupportOverride,
    Tuple{Symbol,Union{Float64,Symbol,Expr,Array{Float64}},Union{Float64,Symbol,Expr,Array{Float64}}}}

_support_args(ov) = ov isa Tuple ? ov[2:end] : ()
_has_interval_bounds(ov) = ov isa Tuple &&
    _symbol_in(ov[1], (:truncated, :restricted, :restricted_half))

"""
    SampledParameter(name, family, args, support_override, label[, arms])

One scalar latent with positional `(arg1, arg2, …)` arguments in
Distributions constructor order (Exponential uses scale). Arguments may read
data, sampled parameters or ordinary definitions. Explicit support follows
SupportOverride; truncation normalizes and restriction preserves the density.

A law chosen by a condition (`x ~ c ? A : B`, or `if`/`elseif`/`else`) has
family `:branch`. Its `arms` are `(condition, law)` pairs, each law itself a
`SampledParameter` of the same name, the last one's condition `true`. Its
`support_override` is the support every arm has (`_law_support`), and its
`args` hold every condition, argument and bound of its arms, so each analysis
of what a law reads sees them. Every other law has no `arms`.
"""
struct SampledParameter
    name::ParamName
    family::Symbol
    args::NamedTuple
    support_override::SupportOverride
    label::Symbol
    arms::Tuple
end
SampledParameter(name, family, args, support_override, label) =
    SampledParameter(name, family, args, support_override, label, ())

"""
    PlateParameter(name, family, args, support_override, range, label)

One per-cell latent parameter VECTOR (`@plate` sampling statement, e.g.
`theta ~ Normal(mu, tau)`): `size` independent draws from `family`, one per
plate cell, packed as one contiguous block. `family`/`args`/`support_override`
follow [`SampledParameter`](@ref) exactly (POSITIONAL `(arg1, …)` keys,
Distributions.jl semantics). Arguments may be shared scalars or per-cell
data/derived columns. `range` is the plate's index set: the `Symbol` of the column `v`
of an `eachindex(v)` / `axes(v, 1)` plate (one cell per entry of bound or
defined `v`), a literal `UnitRange{Int}` defining its own cells (the `1:N`
case), the expression `1:N` whose count `N` binding reads from data, or
`nothing` (the consuming response establishes the
axis in hand-built plans). A
real-support prior (`normal`/`cauchy`/half-versions) lays out identity (an
unconstrained block); positive/unit support constrains per element.
"""
struct PlateParameter
    name::ParamName
    family::Symbol
    args::NamedTuple
    support_override::SupportOverride
    range::Union{Nothing,UnitRange{Int},Symbol,Expr}
    label::Symbol
end
"""Provenance/range default to the consuming response's axis under the name."""
PlateParameter(name::ParamName, family::Symbol, args::NamedTuple,
    support_override::SupportOverride) =
    PlateParameter(name, family, args, support_override, nothing, name)
PlateParameter(name::ParamName, family::Symbol, args::NamedTuple,
    support_override::SupportOverride,
    range::Union{Nothing,UnitRange{Int},Symbol,Expr}) =
    PlateParameter(name, family, args, support_override, range, name)


"""
    VectorParameter(name, family, args, size[, label])

One constrained VECTOR parameter for a leveled response (cutpoints,
thresholds, or a shared simplex), packed as one contiguous block:

- `:ordered_normal` — an ordered cutpoint/threshold vector with an
  elementwise `Normal(arg1, arg2)` prior (Stan `ordered` semantics: no
  factorial normalizer) + the ordered-transform Jacobian. The surface
  `c ~ Ordered(Normal(m, s), n)`; unlinked (a free-standing ordered value)
  it carries a literal extent or a data-only expression resolved at bind.
- `:vector_normal` — a plain (unconstrained, identity-transform) vector
  with an elementwise `Normal(arg1, arg2)` prior (stopping-ratio stage
  thresholds). Cauchy, Laplace, Logistic and StudentT have corresponding
  `:ordered_*` and `:vector_*` element-density families. `:ordered_flat`
  and `:vector_flat` (`args = (;)`) have zero element density: the surface
  `c ~ Ordered(Flat(), n)` and `t[1:n] .~ Flat.()` thresholds.
- `:simplex_dirichlet` — a simplex with a `Dirichlet(arg1)` prior
  (`arg1` a literal concentration vector — frozen data, the
  coefficient-prior precedent) + the log-Jacobian of Stan's simplex
  transform (`simplex_constrain`).
- `:positive_exponential` — a positive K-vector with an elementwise
  `Exponential(arg1)` prior (the joint factor's scales; `arg1` a
  finite positive literal or a scalar parameter/assignment name —
  sampled scale hyperparameters ride the scalar-prior shape).
- `:cholesky_corr_lkj` — a K×K LKJ Cholesky factor with an
  `lkj_corr_cholesky(arg1)` prior (`arg1` the shape hyperparameter,
  a finite positive literal), packing K(K−1)/2 thetas.

`size` is the constrained length (K−1 for thresholds, K for a simplex),
or a bound name or data-only expression resolved at bind. `nothing` fills
from a linked response or concentration. Element prior arguments may be
scalar literals, data or declared values. K=1 is uniform: zero-length
threshold vectors carry no statements/prior/Jacobian, a 1-simplex is
the constant `[1.0]`, and a 1×1 LKJ factor packs zero thetas
(constraining to `[1.0]` with a `0.0` prior node — Stan's K=1 LKJ).
Joint-factor sizes are STRUCTURAL (`size` = the joint width K,
concrete — never `nothing`).
"""
struct VectorParameter
    name::ParamName
    family::Symbol
    args::NamedTuple
    size::Union{Nothing,Int,Symbol,Expr}
    label::Symbol
    # Retain whole-value sizing dependencies after `size` resolves at bind.
    extent_expr::Union{Nothing,Symbol,Expr}
end
VectorParameter(name::ParamName, family::Symbol, args::NamedTuple,
    size::Union{Nothing,Int,Symbol,Expr}, label::Symbol) =
    VectorParameter(name, family, args, size, label,
        size isa Union{Symbol,Expr} ? size : nothing)
"""Provenance defaults to the parameter's own name."""
VectorParameter(name::ParamName, family::Symbol, args::NamedTuple,
    size::Union{Nothing,Int,Symbol,Expr}) =
    VectorParameter(name, family, args, size, name)

"""
    ArrayParameter(name, family, args, dims, support_override, label)

One declared array-valued parameter: a plain value the model reads by
name (`z`, `z[g]`, `z[1]`, `B * w`, `L[2, 1]`), never a hidden
coefficient block. Two kinds of family:

- An elementwise family (any `SAMPLED_ARITY` key): the
  surface `z[1:K] .~ Normal.(mu, s)` — independent draws per element,
  with Distributions.jl `Normal.(…)` broadcast semantics. `args` use
  positional keys `(arg1, …)`; each is a Real literal, a Symbol (a scalar
  parameter/assignment name, an array parameter, a data column, a
  derived column, or a vector-valued assignment — read per element), a
  literal vector (`Expr(:vect, …)`, per element), or a value expression
  (per element). `support_override` follows [`SampledParameter`](@ref)
  (`HalfNormal.(s)` is `:normal` + `:positive`).
- `:lkj_cholesky` — `L ~ LKJCholesky(K, eta)`: the lower-triangular
  Cholesky factor of a K×K correlation matrix (Distributions.jl
  `LKJCholesky(K, eta)` density, `uplo = 'L'`). `args = (arg1 = eta,)`, a
  finite positive literal; `dims` is `[K, K]`.
- A multivariate slice family `<stem>_<slices>` (`mv_slices.jl`):
  `eachrow(B[a, b]) .~ D` (`_rows`), `eachcol(B[a, b]) .~ D` (`_cols`) or
  `b[ax] ~ D` (`_vector`) — every slice of the array one draw of the
  multivariate `D`. Stems: `mvnormal_cholesky` (`args = (arg1 = mean,
  arg2 = factor)`), `mvnormal` (`(arg1 = mean, arg2 = covariance)`),
  `mvt_cholesky` (`(arg1 = nu, arg2 = location, arg3 = factor)` for
  `MvTDistCholesky(nu, mu, F)`), `mvt` (`(arg1 = nu, arg2 = location,
  arg3 = scale)` for `MvTDist(nu, mu, Sigma)`), `dirichlet`
  (`(arg1 = concentration,)`, rows/cols only) and `ordered_normal`
  (`(arg1 = m, arg2 = s, arg3 = K)` for `Ordered(Normal(m, s), K)`,
  rows/cols only). A vector argument is a shared value or a per-slice
  `:(eachrow(M))` / `:(eachcol(M))` expression; matrices and scalars are
  shared. Multivariate normal and Student-t slices are centered (the
  entries are the coordinates); simplex and ordered slices constrain along
  each slice.

A `phi ~ Dirichlet(alpha)` simplex is not an array parameter: it stays a
[`VectorParameter`](@ref), which definitions already read as a model-level
value (`phi[1]`, `cumsum(phi)`, a gather `cum[c]`).

`dims` holds one entry per array axis, each either a literal `Int` (from
`1:K`) or the surface sizing expression, resolved against bound data:
`:(levels(g))` (the sorted distinct values of grouping column `g`; reading
`z[g]` then looks each observation's value up on that axis),
`:(length(levels(g)) - k)` (from `1:length(levels(g)) - k`: a positional
axis of that many elements, `k` a literal ≥ 0, bare `length(levels(g))`
for 0), `:(axes(M, d))` or `:(size(M, d))` (axis `d` of a bound matrix or a
design matrix `M`). Arrays have one or two axes.
"""
struct ArrayParameter
    name::ParamName
    family::Symbol
    args::NamedTuple
    dims::Vector{Any}
    support_override::SupportOverride
    label::Symbol
end
"""Provenance defaults to the parameter's own name."""
ArrayParameter(name::ParamName, family::Symbol, args::NamedTuple,
    dims::Vector{Any}, support_override::SupportOverride) =
    ArrayParameter(name, family, args, dims, support_override, name)


# Explicit support travels with a hyper prior, just as for a sampled prior.
"""
    AssignmentSpec(name, expr)

One scalar temporary (slice 1): `expr` may reference scalar names and
whole-column reductions only. Row-varying (elementwise) assignments fail
closed emitter-side with "precompute the column". A bare `Symbol` aliases
another scalar name; a bare `Real` is a folded literal.
"""
struct AssignmentSpec
    name::Symbol
    expr::Union{Expr,Symbol,Real}
    label::Symbol
end
"""Provenance defaults to the assignment's own name."""
AssignmentSpec(name::Symbol, expr::Union{Expr,Symbol,Real}) =
    AssignmentSpec(name, expr, name)

"""
    VectorAssignmentSpec(name, expr)

One in-graph derived column (contract v3): `expr` is elementwise over bound
raw columns (dotted arithmetic/comparisons/math, `ifelse`, bare-column
reductions as scalar subterms) plus scalar parameter/assignment references.
Length is `n_obs` by construction (every admitted form preserves length);
the generator emits the computation into the kernel body and `bound=`
partial evaluation folds data-only derivations exactly once (the StanBlocks
transformed-data analog). A bare-`Symbol` `expr` aliases another column
(raw or derived). Factors take raw grouping columns only (levels need
pre-evaluation knowledge); continuous/offset terms and reduction arguments
admit derived names.
"""
struct VectorAssignmentSpec
    name::Symbol
    expr::Union{Expr,Symbol}
    label::Symbol
end
"""Provenance defaults to the derived column's own name."""
VectorAssignmentSpec(name::Symbol, expr::Union{Expr,Symbol}) =
    VectorAssignmentSpec(name, expr, name)

"""
    ScanSetup(target, index, kind, family, args, expr[, support])

One literal-index seed fill of a `@scan` carried array `target`, mirroring
[`ScanStep`](@ref):

- `kind === :sample` — `target[index] ~ Dist(args…)`: a sampled seed.
  `family` is an internal family symbol (see the surface's
  `_PARAM_FAMILIES`), `args` the positional distribution-argument
  expressions and `support` its `SupportOverride` (`restricted`,
  `truncated` and half priors, as for a scalar parameter); `expr` is
  `nothing`.
- `kind === :assign` — `target[index] = expr`: a deterministic seed (a
  literal, or an expression over scalar parameters, definitions and earlier
  seeds). `family`/`args`/`support` are `nothing`.
"""
struct ScanSetup
    target::Symbol
    index::Int
    kind::Symbol
    family::Union{Symbol,Nothing}
    args::Union{Vector{Any},Nothing}
    expr::Any
    support::SupportOverride
end
ScanSetup(target, index, kind, family, args, expr) =
    ScanSetup(target, index, kind, family, args, expr, nothing)

"""
    ScanStep(kind, target, indexed, family, args, expr[, support])

One `@scan` recurrence-body statement.

- `kind === :sample` — a `~` statement: a carried array at the loop index
  (`indexed = true`, `target` one of the scan's `states`, centered form) or a
  fresh per-step local innovation (`indexed = false`, non-centered form).
  `family`/`args`/`support` describe the distribution, as for a
  [`ScanSetup`](@ref); `expr` is `nothing`.
- `kind === :assign` — a `=` statement: a carried array's deterministic write
  (`indexed = true`) or a per-step deterministic local (`indexed = false`).
  `expr` is the RHS AST; `family`/`args`/`support` are `nothing`.

Statements run in order, as in a Julia loop body: a step reads a carried
array's backward lags `a[t - k]`, its current value `a[t]` once an earlier
step wrote it, and locals defined by earlier steps.
"""
struct ScanStep
    kind::Symbol
    target::Symbol
    indexed::Bool
    family::Union{Symbol,Nothing}
    args::Union{Vector{Any},Nothing}
    expr::Any
    support::SupportOverride
end
ScanStep(kind, target, indexed, family, args, expr) =
    ScanStep(kind, target, indexed, family, args, expr, nothing)

# The value expressions a seed or step reads: a sampled statement's
# distribution arguments and support bounds, an assignment's expression.
_scan_reads(st::Union{ScanSetup,ScanStep}) = st.kind === :sample ?
    Any[st.args..., _support_args(st.support)...] : Any[st.expr]

"""
    ScanSpec(states, loopvar, lo, hi, setup, step, maxlag, label)

One sequential recurrence (`@scan begin <setup>; for loopvar in lo:hi … end end`):
the carried arrays `states` (in first-seed order; one or more — a tuple
carry), the loop variable and range `lo:hi` (`hi` a literal `Int` or a data
length `Symbol`), the ordered `setup` seed fills (every carried array seeded at
`1:lo-1`), the ordered recurrence `step`s, and the maximum backward lag read.
Each carried array is a plan-level latent the recurrence produces (the value
visible after the block); the per-step locals and `loopvar` are scoped to the
recurrence and never enter the plan name table.
"""
struct ScanSpec
    states::Vector{Symbol}
    loopvar::Symbol
    lo::Int
    hi::Union{Symbol,Int}
    setup::Vector{ScanSetup}
    step::Vector{ScanStep}
    maxlag::Int
    label::Symbol
end

"""
    LevelMap(predictor, column, values, source, subset)

Ordered level values sizing one full-rank factor term: `values` is the
coefficient position↔level mapping (binder-evaluated from the grouping
column, `[]` pre-bind). `source` is the levels function (`:levels`
only). `subset` selects from `DataAPI.levels(column)`: `:` (full cover),
a literal `UnitRange{Int}`, a literal `Vector{Int}` of positions, or
`(lo, :end)`. Keyed by `(predictor, column)` — one map per factor term.
"""
struct LevelMap
    predictor::Symbol
    column::ColumnRef
    values::Vector
    source::Symbol
    subset::Union{Colon,UnitRange{Int},Vector{Int},Tuple{Int,Symbol},Tuple{Int,Int,Symbol}}
end

"""
    DesignMatrix(name, columns, label)

One user-bound design matrix (`X = hcat(ones(length(x1)), x1, x2)`): `columns` in hcat
order, `nothing` marking intercept-ones positions. Data/derived columns
only (length-n by bind/construction); latent, scan, parameter, and
nested-matrix names are rejected — the SB `me` mirror stays affine and
nested `hcat` stays a follow-up. The generator emits each matrix once
(`X = Float64.(hcat(...))`); `MatrixTerm`s reference it by name
and splice `X * view(coef, ...)` matvecs. Width is static
(`length(columns)`); the surface sizes coefficient vectors from it.

A matrix no matrix term reads is a VALUE matrix (the
program reads `X` as a matrix: `var.(eachcol(X))`, `X * v` over an array):
[`bind_data`](@ref) builds it from its data columns and binds it under its
name, so every reader sees a bound data matrix
(`_value_design_matrix_names`).
"""
struct DesignMatrix
    name::Symbol
    columns::Vector{Union{Nothing,Symbol}}
    label::Symbol
end

"""A lexical submodel call: its authored path, return-value binding, and
local bindings. Identifiers are private plan names; `path` and local keys
are author names. A per-cell call owns arrays of its scalar local values."""
struct SubmodelScope
    path::Tuple{Vararg{Symbol}}
    binding::Symbol
    locals::Dict{Symbol,Symbol}
    per_cell::Bool
    # The authored callable and its formal-to-actual argument map survive
    # lexical expansion. Backends may outline this scope without guessing a
    # definition from dotted names. Native execution still uses the expanded
    # transparent graph.
    source::Any
end
SubmodelScope(path, binding, locals, per_cell) =
    SubmodelScope(path, binding, locals, per_cell, nothing)

function _scope_name_paths(scopes::Vector{SubmodelScope})
    paths = Dict{Symbol,Tuple{Vararg{Symbol}}}()
    for scope in scopes, (local_name, identifier) in scope.locals
        paths[identifier] = (scope.path..., local_name)
    end
    return paths
end

"""
    FrozenValues(values::NamedTuple, inputs::NamedTuple)

Data-only definitions frozen by value: what [`frozen_values`](@ref) reads
from a binding and [`bind_data`](@ref)'s `frozen` keyword binds in place of
evaluating them. `values` holds each definition's value. `inputs` describes
each data input those definitions read, as `(type, size)`: the type the
program declares for it (`Vector{Float64}`, `Float64`, …) and its size, never
its values. Arrays of arrays also record `elements`, the same descriptors
recursively for their elements, retaining ragged shapes. A binding that leaves
such an input out binds it absent with that type and size, so the program is
the one a binding with the input generates.
"""
struct FrozenValues
    values::NamedTuple
    inputs::NamedTuple
end
FrozenValues() = FrozenValues((;), (;))
Base.isempty(f::FrozenValues) = isempty(f.values)
Base.:(==)(a::FrozenValues, b::FrozenValues) = a.values == b.values && a.inputs == b.inputs
Base.isequal(a::FrozenValues, b::FrozenValues) =
    isequal(a.values, b.values) && isequal(a.inputs, b.inputs)
Base.hash(f::FrozenValues, h::UInt) = hash(f.inputs, hash(f.values, hash(FrozenValues, h)))

"""
    CellGeometry

The geometry of an undotted `@plate` cell latent `c[i] ~ F(args…)`
(`cell_latent.jl`): the authored name, the `ParameterGeometry` that
`sampling_geometry(F, args, ())` returned at lowering, the definitions holding
each index's constrained shape and packed block bounds, how the host reads each
argument at an index (`:cells => column` for a per-index value, `:shared =>
expression` otherwise; keywords likewise), and the graph values summing the
cells' log-Jacobians and prior densities. These retain authored provenance
without asking consumers to parse generated names.
"""
struct CellGeometry
    name::Symbol
    geometry::Any
    shapes::Symbol
    offsets::Symbol
    arguments::Vector{Pair{Symbol,Any}}
    keywords::Vector{Pair{Symbol,Pair{Symbol,Any}}}
    logjac::Symbol
    prior::Symbol
end

mutable struct _BindingData
    const lock::ReentrantLock
    const values::Dict{Symbol,Any}
    # Neither the graph key nor the graph-owned policy cache is kept alive by
    # the binding. Its separate cleanup token is the weak cache owner.
    const graphs::WeakKeyDict{Graph,WeakRef}
    const cache_owner::ReactiveKernels._GraphBindingOwner
    const response_cell_ranks::Dict{Symbol,Int}
end
_BindingData(ranks = Dict{Symbol,Int}()) =
    _BindingData(ReentrantLock(), Dict{Symbol,Any}(), WeakKeyDict{Graph,WeakRef}(),
        ReactiveKernels._GraphBindingOwner(), ranks)

# The expanded author program is used only by native random queries. Density
# planning, row counts and the numerical build cache do not read this field.
struct _DrawSource
    model::Expr
    generated::Expr
    mod::Module
    inputs::Set{Symbol}
    observed::Set{Symbol}
    scopes::Vector{SubmodelScope}
end

"""
    StructuralPlan(responses, predictors, population_priors, parameters,
                   assignments, derived, columns, n_obs)

Complete emitter→thin-layer input. `columns` maps RAW-column names to plain
vectors (derived columns are never bound — they compute in-graph from
`derived`); `parameters`, `assignments`, `derived`, each `plate_parameters`
latent, each `vector_parameters` latent, and each `scans` state share one
name table (duplicates rejected). N≥1 independent responses; shared
predictor Symbols allowed. `levelmaps` sizes every factor term
(binder-evaluated values); `plate_parameters` carries per-cell latents,
`vector_parameters` leveled-response latents (cutpoints/thresholds/simplexes),
`scans` sequential-recurrence latents, and
`matrices` user-bound design matrices referenced by `MatrixTerm`s
(empty for a plain population-GLM plan). `array_parameters` are the
declared array-valued parameters ([`ArrayParameter`](@ref)) the model reads
by name. `submodel_scopes` records lexical author paths separately from
the private identifiers used by the mathematical plan. `cell_broadcasts`
maps each response observed by a dotted `@plate` cell (`y[i] .~ D.(…)`) to
the names that cell reads per index; when the bound response holds one
array per index, each cell broadcasts over its own entries.
`named_values` keeps each authored alias the lowering absorbed addressable
by its name: `name => node` binds `name` to the graph value `node`.
`factors` are distribution densities on deterministic definitions; they add
no coordinate or transform and contribute to `prior`, or to `likelihood`
when explicitly conditioned. A [`SampledParameter`](@ref) factor is a
scalar density (`d ~ Normal(m, s)`); an [`ArrayParameter`](@ref) factor is
the density of a vector definition, elementwise (`d .~ Normal.(m, s)`, a
built-in scalar family with no dims) or joint (`d ~ MvNormal(m, S)`, the
`<stem>_vector` slice family).
`cell_priors` names scalar sums of conditional draw densities computed by
retained cell scans; their coordinates and transforms belong to ordinary
array parameters.
`frozen` holds the data-only definitions a binding takes by value
([`FrozenValues`](@ref), `bind_data(…; frozen)`); it is empty otherwise.
`cell_latents` maps the packed array parameter of each dotted `@plate` cell
latent (`v[i] .~ D.(…)` over arrays) to its authored name and the data-only
definition holding each index's dimensions; draws show it as one array per
index under that name.
`cell_geometries` maps the packed array parameter of each undotted `@plate`
cell latent with a caller-owned joint geometry (`c[i] ~ F(…)`) to its
`CellGeometry`; draws show it as one
constrained value per index under the authored name.
`number_arguments` names the data an undotted constructor under `.~` reads
as an argument (`x[1:n] .~ Normal(m, s)` with data `m`): the constructor is
one distribution, so each binding requires a number there and raises the
paired message, which names the dotted constructor, for an array.
"""
struct StructuralPlan
    responses::Vector{LikelihoodSpec}
    predictors::Vector{PredictorSpec}
    population_priors::Vector{PopulationPrior}
    parameters::Vector{SampledParameter}
    assignments::Vector{AssignmentSpec}
    derived::Vector{VectorAssignmentSpec}
    columns::Dict{Symbol,ColumnData}
    n_obs::Int
    roles::Dict{Symbol,Symbol}
    levelmaps::Vector{LevelMap}
    plate_parameters::Vector{PlateParameter}
    scans::Vector{ScanSpec}
    vector_parameters::Vector{VectorParameter}
    matrices::Vector{DesignMatrix}
    array_parameters::Vector{ArrayParameter}
    submodel_scopes::Vector{SubmodelScope}
    conditioned::Set{Symbol}
    indexed_observations::Set{Symbol}
    external_observations::Vector{SampledParameter}
    cell_broadcasts::Dict{Symbol,Vector{Symbol}}
    named_values::Vector{Pair{Symbol,Symbol}}
    factors::Vector{Union{SampledParameter,ArrayParameter}}
    # Scalar graph values containing conditional priors emitted inside cells.
    cell_priors::Vector{Symbol}
    # Data-only definitions a binding takes by value (`bind_data(…; frozen)`).
    frozen::FrozenValues
    # Packed array of each dotted cell latent => (authored name, dimensions).
    cell_latents::Dict{Symbol,Tuple{Symbol,Symbol}}
    # Packed array of each joint cell latent => its caller-owned geometry.
    cell_geometries::Dict{Symbol,CellGeometry}
    # Runtime data, owned by this binding and excluded from structural keys.
    data_values::Union{Nothing,_BindingData}
    # Authored prose and provenance, excluded from numerical analysis/cache keys.
    documentation::Vector{RKPPLDocumentation}
    # Finite integer declarations integrated out by the generated graph.
    marginalized_integers::Vector{Symbol}
    # Dotted observations inside a second explicitly authored plate.
    nested_broadcasts::Set{Symbol}
    draw_source::Union{Nothing,_DrawSource}
    # Data an undotted constructor reads as an argument => its refusal.
    number_arguments::Vector{Pair{Symbol,String}}
    # Internal selected response columns retain their authored public names.
    observation_names::Dict{Symbol,Symbol}

    # Every entry point, including the all-fields copy used by `_with`,
    # sees complete response metadata before interpreting a range. A mi
    # range filters packed Jobs and therefore keeps its distinct form.
    function StructuralPlan(responses, predictors, population_priors, parameters,
            assignments, derived, columns, n_obs, roles, levelmaps,
            plate_parameters, scans, vector_parameters, matrices, array_parameters,
            submodel_scopes, conditioned, indexed_observations, external_observations,
            cell_broadcasts, named_values, factors, cell_priors, frozen, cell_latents,
            cell_geometries, data_values, documentation, marginalized_integers,
            nested_broadcasts, draw_source, number_arguments,
            observation_names = Dict{Symbol,Symbol}())
        return new(_canonical_response_ranges(responses), predictors,
            population_priors, parameters, assignments, derived, columns, n_obs,
            roles, levelmaps, plate_parameters, scans, vector_parameters, matrices,
            array_parameters, submodel_scopes, conditioned, indexed_observations,
            external_observations, cell_broadcasts, named_values, factors, cell_priors,
            frozen, cell_latents, cell_geometries, data_values, documentation,
            marginalized_integers, nested_broadcasts, draw_source, number_arguments,
            observation_names)
    end
end

_observation_name(plan::StructuralPlan, name::Symbol) =
    get(plan.observation_names, name, name)

function _canonical_response_ranges(responses)
    values = convert(Vector{LikelihoodSpec}, responses)
    selected(r) = r.mi_jobs === nothing && r.range isa UnitRange
    any(selected, values) || return values
    return LikelihoodSpec[selected(r) ? _with(r; range = Expr(:ref, r.response,
        Expr(:call, :(:), first(r.range), last(r.range)))) : r for r in values]
end

# Full positional constructor used by existing programmatic plans.
StructuralPlan(responses, predictors, population_priors, parameters, assignments,
    derived, columns, n_obs, roles, levelmaps, plate_parameters, scans, vector_parameters,
    matrices, array_parameters, submodel_scopes, conditioned, indexed_observations,
    external_observations, cell_broadcasts, named_values, factors, cell_priors, frozen,
    cell_latents, cell_geometries, data_values, documentation, marginalized_integers,
    nested_broadcasts, draw_source::Union{Nothing,_DrawSource}) =
    StructuralPlan(responses, predictors, population_priors,
        parameters, assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes, conditioned,
        indexed_observations, external_observations, cell_broadcasts, named_values, factors,
        cell_priors, frozen, cell_latents, cell_geometries, data_values, documentation,
        marginalized_integers, nested_broadcasts, draw_source, Pair{Symbol,String}[])

StructuralPlan(responses, predictors, population_priors, parameters, assignments,
    derived, columns, n_obs, roles, levelmaps, plate_parameters, scans, vector_parameters,
    matrices, array_parameters, submodel_scopes, conditioned, indexed_observations,
    external_observations, cell_broadcasts, named_values, factors, cell_priors, frozen,
    cell_latents, cell_geometries, data_values, documentation, marginalized_integers,
    nested_broadcasts) = StructuralPlan(responses, predictors, population_priors,
        parameters, assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes, conditioned,
        indexed_observations, external_observations, cell_broadcasts, named_values, factors,
        cell_priors, frozen, cell_latents, cell_geometries, data_values, documentation,
        marginalized_integers, nested_broadcasts, nothing)

StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters, matrices, array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations,
    cell_broadcasts, named_values, factors, cell_priors, frozen::FrozenValues,
    cell_latents::Dict{Symbol,Tuple{Symbol,Symbol}},
    cell_geometries::Dict{Symbol,CellGeometry}, data_values::Union{Nothing,_BindingData},
    documentation::Vector{RKPPLDocumentation}, marginalized_integers::Vector{Symbol}) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        cell_broadcasts, named_values, factors, cell_priors, frozen, cell_latents,
        cell_geometries, data_values, documentation, marginalized_integers, Set{Symbol}())

StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters, matrices, array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations,
    cell_broadcasts, named_values, factors, cell_priors, frozen::FrozenValues,
    cell_latents::Dict{Symbol,Tuple{Symbol,Symbol}},
    cell_geometries::Dict{Symbol,CellGeometry}, data_values::Union{Nothing,_BindingData},
    documentation::Vector{RKPPLDocumentation}) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        cell_broadcasts, named_values, factors, cell_priors, frozen, cell_latents,
        cell_geometries, data_values, documentation, Symbol[])

# Plans authored before retained docstrings carry no documentation.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters, matrices, array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations,
    cell_broadcasts, named_values, factors, cell_priors, frozen::FrozenValues,
    cell_latents::Dict{Symbol,Tuple{Symbol,Symbol}},
    cell_geometries::Dict{Symbol,CellGeometry}, data_values::Union{Nothing,_BindingData}) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        cell_broadcasts, named_values, factors, cell_priors, frozen, cell_latents,
        cell_geometries, data_values, RKPPLDocumentation[])

# The former all-fields constructor creates an unbound structural plan.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters, matrices, array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations,
    cell_broadcasts, named_values, factors, cell_priors, frozen::FrozenValues,
    cell_latents::Dict{Symbol,Tuple{Symbol,Symbol}},
    cell_geometries::Dict{Symbol,CellGeometry}) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        cell_broadcasts, named_values, factors, cell_priors, frozen, cell_latents,
        cell_geometries, nothing)

# Plans authored before joint cell latents carry none.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters, matrices, array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations,
    cell_broadcasts, named_values, factors, cell_priors, frozen::FrozenValues,
    cell_latents::Dict{Symbol,Tuple{Symbol,Symbol}}) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        cell_broadcasts, named_values, factors, cell_priors, frozen, cell_latents,
        Dict{Symbol,CellGeometry}())

# Plans authored before dotted cell latents over arrays carry none.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters, matrices, array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations,
    cell_broadcasts, named_values, factors, cell_priors, frozen::FrozenValues) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        cell_broadcasts, named_values, factors, cell_priors, frozen,
        Dict{Symbol,Tuple{Symbol,Symbol}}())

# Plans authored before frozen definitions carry none.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters, matrices, array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations,
    cell_broadcasts, named_values, factors, cell_priors) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        cell_broadcasts, named_values, factors, cell_priors, FrozenValues())

# Plans authored before cell-local conditional priors carry none.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters, matrices, array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations,
    cell_broadcasts, named_values, factors) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters, matrices, array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        cell_broadcasts, named_values, factors, Symbol[])

# Full-positional plans built before deterministic factors carry none.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters, matrices, array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations,
    cell_broadcasts, named_values) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps,
        plate_parameters, scans, vector_parameters, matrices,
        array_parameters, submodel_scopes, conditioned, indexed_observations,
        external_observations, cell_broadcasts, named_values,
        SampledParameter[])

# The former full constructor has no optimized authored names.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters,
    matrices,
    array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations, cell_broadcasts) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters,
        matrices,
        array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        cell_broadcasts, Pair{Symbol,Symbol}[])

# The former full constructor has no dotted-cell observations.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters,
    matrices,
    array_parameters, submodel_scopes,
    conditioned, indexed_observations, external_observations) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters,
        matrices,
        array_parameters, submodel_scopes,
        conditioned, indexed_observations, external_observations,
        Dict{Symbol,Vector{Symbol}}())

# The former full constructor has no external observations.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters,
    matrices,
    array_parameters, submodel_scopes,
    conditioned, indexed_observations) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters,
        matrices,
        array_parameters, submodel_scopes,
        conditioned, indexed_observations, SampledParameter[])

StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters,
    matrices,
    array_parameters, submodel_scopes,
    conditioned) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters,
        matrices,
        array_parameters, submodel_scopes,
        conditioned, Set{Symbol}())

StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters,
    matrices,
    array_parameters, submodel_scopes) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
        scans, vector_parameters,
        matrices,
        array_parameters, submodel_scopes,
        Set{Symbol}())

# Existing full-positional plans have no lexical submodel metadata.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters,
    matrices, array_parameters) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps,
        plate_parameters, scans,
        vector_parameters, matrices,
        array_parameters, SubmodelScope[])

# Pre-array full-positional constructor: plans built before
# `array_parameters` existed keep working with none.
StructuralPlan(responses, predictors, population_priors, parameters,
    assignments, derived, columns, n_obs, roles, levelmaps, plate_parameters,
    scans, vector_parameters,
    matrices) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, columns, n_obs, roles, levelmaps,
        plate_parameters, scans,
        vector_parameters, matrices,
        ArrayParameter[])

# Pre-extension full-positional constructor (9-arg): callers that built a plan
# before `levelmaps`/`scans`/`vector_parameters`
# nodes existed keep working with all empty.
StructuralPlan(
    responses::Vector{LikelihoodSpec},
    predictors::Vector{PredictorSpec},
    population_priors::Vector{PopulationPrior},
    parameters::Vector{SampledParameter},
    assignments::Vector{AssignmentSpec},
    derived::Vector{VectorAssignmentSpec},
    columns::AbstractDict{Symbol},
    n_obs::Int,
    roles::Dict{Symbol,Symbol}) =
    StructuralPlan(responses, predictors, population_priors, parameters,
        assignments, derived, _checked_columns(columns), n_obs, roles,
        LevelMap[], PlateParameter[], ScanSpec[],
        VectorParameter[],
        DesignMatrix[])

"""Column roles: what a bound column IS (CV travel + program transforms read
this). Inferred at bind; explicit roles override. Unbound plans carry none."""
const COLUMN_ROLES =
    (:response, :predictor, :weight, :evidence, :trials, :group, :data)

# Compatibility constructor: 7-arg positional construction (pre-roles,
# pre-derived, pre-levelmaps) keeps working with empties; the
# emitter/serializer path is unaffected.
function StructuralPlan(
        responses::Vector{LikelihoodSpec},
        predictors::Vector{PredictorSpec},
        population_priors::Vector{PopulationPrior},
        parameters::Vector{SampledParameter},
        assignments::Vector{AssignmentSpec},
        columns::AbstractDict{Symbol},
        n_obs::Int;
        roles::Dict{Symbol,Symbol} = Dict{Symbol,Symbol}(),
        derived::Vector{VectorAssignmentSpec} = VectorAssignmentSpec[],
        levelmaps::Vector{LevelMap} = LevelMap[],
        plate_parameters::Vector{PlateParameter} = PlateParameter[],
        scans::Vector{ScanSpec} = ScanSpec[],
        vector_parameters::Vector{VectorParameter} = VectorParameter[],
        matrices::Vector{DesignMatrix} = DesignMatrix[],
        array_parameters::Vector{ArrayParameter} = ArrayParameter[],
        submodel_scopes::Vector{SubmodelScope} = SubmodelScope[],
        conditioned::Set{Symbol} = Set{Symbol}(),
        indexed_observations::Set{Symbol} = Set{Symbol}(),
        external_observations::Vector{SampledParameter} = SampledParameter[],
        cell_broadcasts::Dict{Symbol,Vector{Symbol}} = Dict{Symbol,Vector{Symbol}}(),
        named_values::Vector{Pair{Symbol,Symbol}} = Pair{Symbol,Symbol}[],
        factors::AbstractVector{<:Union{SampledParameter,ArrayParameter}} =
            Union{SampledParameter,ArrayParameter}[],
        cell_priors::Vector{Symbol} = Symbol[],
        frozen::FrozenValues = FrozenValues(),
        cell_latents::Dict{Symbol,Tuple{Symbol,Symbol}} =
            Dict{Symbol,Tuple{Symbol,Symbol}}(),
        cell_geometries::Dict{Symbol,CellGeometry} = Dict{Symbol,CellGeometry}(),
        documentation::Vector{RKPPLDocumentation} = RKPPLDocumentation[])
    return StructuralPlan(responses, predictors, population_priors,
        parameters, assignments, derived, _checked_columns(columns), n_obs,
        roles, levelmaps, plate_parameters, scans,
        vector_parameters, matrices,
        array_parameters, submodel_scopes, conditioned, indexed_observations,
        external_observations, cell_broadcasts, named_values, factors, cell_priors,
        frozen, cell_latents, cell_geometries, nothing, documentation)
end

# Every definition of `plan`: its assignments, then its per-observation
# (`derived`) ones. Iterating them builds no tuple of the definitions, whose
# type would have one parameter per definition.
_definitions(plan::StructuralPlan) = Iterators.flatten((plan.assignments, plan.derived))
# Their names, once per structure (shared: callers only test membership).
_defined_names(plan::StructuralPlan) = _structural_set(plan, (:defined_names,);
        columns = :none, fresh = false) do
    Set{Symbol}(d.name for d in _definitions(plan))
end
# The derived definitions' expressions by name, once per structure (shared).
_derived_exprs(plan::StructuralPlan)::Dict{Symbol,Any} = _structural(plan, (:derived_exprs,);
        columns = :none, fresh = false) do
    Dict{Symbol,Any}(d.name => d.expr for d in plan.derived)
end

"""The definition named `name` (an assignment before a derived one, which
`derived = false` excludes), or `nothing`."""
function _find_definition(plan::StructuralPlan, name; derived::Bool = true)
    i = findfirst(a -> a.name === name, plan.assignments)
    i === nothing || return plan.assignments[i]
    derived || return nothing
    j = findfirst(d -> d.name === name, plan.derived)
    return j === nothing ? nothing : plan.derived[j]
end

"""Find a design matrix by name, or `nothing`."""
function _find_matrix(plan::StructuralPlan, name::Symbol)
    i = findfirst(m -> m.name === name, plan.matrices)
    return i === nothing ? nothing : plan.matrices[i]
end

"""Value matrices of `plan`: design matrices no `MatrixTerm` reads. The
program reads each as a matrix value, so
[`bind_data`](@ref) builds it from its columns and binds it as data."""
function _value_design_matrix_names(plan::StructuralPlan)
    used = Set{Symbol}()
    for pred in plan.predictors, t in pred.terms
        # A malformed hand-built term (`_validate_matrix_term` names it)
        # references no matrix here.
        t.kind === MatrixTerm || continue
        X = get(t.options, :matrix, nothing)
        X isa Symbol && push!(used, X)
    end
    return Set{Symbol}(m.name for m in plan.matrices if m.name ∉ used)
end

"""Per-element prior addressees of a design matrix in column order
(`:Intercept` at intercept positions, the column otherwise)."""
_matrix_element_addressees(m::DesignMatrix) =
    Symbol[c === nothing ? :Intercept : c for c in m.columns]

"""Bound plans carry columns or a resolved observation-free execution size.
[`bind_data`](@ref) also binds prior-only programs with no input columns."""
isbound(plan::StructuralPlan) = !isempty(plan.columns) ||
    (plan.n_obs > 0 && !_has_observation_axis(plan))

"""Canonical likelihood links, retained for family vocabulary and stable routes.
Predictor metadata does not transform a value or restrict another use.
Multinomial/Categorical name a
simplex vector parameter instead of a linear predictor, so they skip the
triple (the scan-state precedent) and validate on the simplex path."""
const _CANONICAL_TRIPLES = (
    (GaussianFam, IdentityLink, IdentityLink),
    (BernoulliLogitFam, LogitLink, IdentityLink),
    (BernoulliLogitFam, LogitLink, LogitLink),
    (PoissonLogFam, LogLink, LogLink),
    (BinomialLogitFam, LogitLink, IdentityLink),
    (NegativeBinomial2Fam, LogLink, LogLink),
    (GammaLogFam, LogLink, LogLink),
    (BernoulliProbitFam, ProbitLink, IdentityLink),
    (BernoulliCloglogFam, CloglogLink, IdentityLink),
    (BinomialProbitFam, ProbitLink, IdentityLink),
    (BinomialCloglogFam, CloglogLink, IdentityLink),
    (BetaLogitFam, LogitLink, IdentityLink),
    (BetaShapeFam, IdentityLink, IdentityLink),
    (CategoricalLogitFam, LogitLink, IdentityLink),
    (OrderedLogisticFam, LogitLink, IdentityLink),
    (OrdinalFam, LogitLink, IdentityLink),
    (OrdinalFam, ProbitLink, IdentityLink),
    (OrdinalFam, CloglogLink, IdentityLink),
    (StudentTFam, IdentityLink, IdentityLink),
    (HurdlePoissonFam, LogLink, LogLink),
    (ZeroInflatedPoissonFam, LogLink, LogLink),
    (InverseGaussianFam, LogLink, LogLink),
    (BetaBinomial2Fam, LogitLink, IdentityLink),
    (VonMisesFam, IdentityLink, IdentityLink),
    (NegativeBinomialFam, LogLink, LogLink),
    (ExponentialLogFam, LogLink, LogLink),
    (LogNormalFam, IdentityLink, IdentityLink),
    (WeibullFam, LogLink, LogLink),
    (GammaValueFam, IdentityLink, IdentityLink),
    (WeibullValueFam, IdentityLink, IdentityLink),
)

# Predictor metadata never applies a transform. Each scalar likelihood
# parameter owns its use-site inverse; categorical/ordinal links retain
# their distribution-specific meaning.
const _VALUE_LINK_FAMILIES = (GaussianFam, BernoulliLogitFam, PoissonLogFam,
    BinomialLogitFam, NegativeBinomial2Fam, GammaLogFam, BetaLogitFam,
    StudentTFam, HurdlePoissonFam, ZeroInflatedPoissonFam, InverseGaussianFam,
    BetaBinomial2Fam, VonMisesFam, NegativeBinomialFam, ExponentialLogFam,
    LogNormalFam, WeibullFam, GammaValueFam, ZeroInflatedBinomialFam)
const ADMITTED_TRIPLES = Tuple((family, link, predictor_link)
    for (family, canonical, _) in (_CANONICAL_TRIPLES...,
        (ZeroInflatedBinomialFam, IdentityLink, IdentityLink))
    for link in (family in _VALUE_LINK_FAMILIES ? instances(LinkFunction) : (canonical,))
    for predictor_link in instances(LinkFunction))

"""Positional arity per sampled family (Distributions.jl order; `:student_t`
is `(nu, mu, sigma)` in Stan order, matching the response spelling)."""
const SAMPLED_ARITY = Dict{Symbol,Int}(
    :binomial => 2,
    :bernoulli => 1,
    :categorical => 1,
    :discrete_uniform => 2,
    :poisson => 1,
    :negative_binomial => 2,
    :normal => 2,
    :cauchy => 2,
    :exponential => 1,
    :gamma => 2,
    :lognormal => 2,
    :beta => 2,
    :inverse_gamma => 2,
    :student_t => 3,
    :laplace => 2,
    :logistic => 2,
    :uniform => 2,
    :weibull => 2,
    :flat => 0,
)

"""Inferred unconstrained support per sampled family (`:flat` = real;
`:uniform` bounds come from its literal args)."""
const SAMPLED_SUPPORT = Dict{Symbol,Symbol}(
    :binomial => :integer,
    :bernoulli => :integer,
    :categorical => :integer,
    :discrete_uniform => :integer,
    :poisson => :integer,
    :negative_binomial => :integer,
    :normal => :real,
    :cauchy => :real,
    :flat => :real,
    :student_t => :real,
    :laplace => :real,
    :logistic => :real,
    :exponential => :positive,
    :gamma => :positive,
    :lognormal => :positive,
    :inverse_gamma => :positive,
    :beta => :unit,
    :uniform => :interval,
    :weibull => :positive,
    # A law chosen by a condition: its own support override is its arms' one
    # support, given on the real line.
    :branch => :real,
)

"""Admitted per-addressee population-prior families (prior-vocab slice)."""
const POPULATION_FAMILIES =
    (:normal, :student_t, :cauchy, :laplace, :logistic, :flat, :uniform)

"""Real-support families symmetric about their location: a `:positive`
half at a literal-zero location renormalizes by exactly `+log(2)`."""
const SYMMETRIC_SAMPLED_FAMILIES =
    (:normal, :cauchy, :student_t, :laplace, :logistic)

"""Admitted emitter-side term names."""
const TERM_NAMES = Dict{Symbol,TermKind}(
    :intercept => InterceptTerm,
    :continuous => ContinuousTerm,
    :factor => FactorTerm,
    :offset => OffsetTerm,
    :scan_summand => ScanSummandTerm,
    :matrix => MatrixTerm,
    :composed => ComposedTerm,
)

"""Allowlisted assignment functions (slice 1: scalar ops + whole-column
reductions; elementwise math over columns deferred with vector assignments;
the AR(1) slice adds `tanh` for the `phi = tanh(phi_raw)` stationarity map).
`logistic` is the inverse logit, the same function its dotted form
broadcasts (`_ppl_logistic`)."""
const ASSIGNMENT_FNS = (
    :+, :-, :*, :/, :^,
    :log, :log10, :log1p, :exp, :expm1, :sqrt, :abs, :tanh, :logaddexp,
    :logistic,
    :sum, :mean, :std, :var, :minimum, :maximum, :length,
)

"""Whole-column reductions (their single argument must be a bare column)."""
const REDUCTION_FNS = (:sum, :mean, :std, :var, :minimum, :maximum, :length)

"""Dotted operators admitted in derived-column expressions (elementwise)."""
const ELEMENTWISE_OPS =
    (:.+, :.-, :.*, :./, :.^, :.%, :.==, :.!=, :.<, :.>, :.<=, :.>=)

"""Dotted comparisons (the `ifelse` condition vocabulary)."""
const ELEMENTWISE_COMPARISONS = (:.==, :.!=, :.<, :.>, :.<=, :.>=)

"""Dotted math functions admitted in derived columns (`f.(x)` parses to
`Expr(:., f, ...)`; single-argument, mirroring the scalar math subset —
plus two-argument `logaddexp` for occupancy marginalization)."""
const ELEMENTWISE_FNS =
    (:log, :log10, :log1p, :exp, :expm1, :sqrt, :abs, :logaddexp, :logistic)

"""Operand count of a built-in elementwise map (`ifelse.(c, x, y)`,
`logaddexp.(a, b)`; every other one takes one)."""
const ELEMENTWISE_FN_ARITY = Dict{Symbol,Int}(:ifelse => 3, :logaddexp => 2)
_elementwise_arity(f::Symbol) = get(ELEMENTWISE_FN_ARITY, f, 1)
_operands_phrase(n::Int) = ("one", "two", "three")[n] *
    (n == 1 ? " operand" : " operands")

const _ADDITIONAL_LOCATION_SCALE_FAMILIES = Tuple(
    _location_scale_family(_LOCATION_SCALE_LAWS[k]) for k in sort!(collect(keys(_LOCATION_SCALE_LAWS)))
    if _location_scale_family(_LOCATION_SCALE_LAWS[k]) ∉ (GaussianFam, LogNormalFam, StudentTFam))

"""Built-in families the thin layer can lower. Model-defined location-scale
kernels are checked from their ports and density when the model lowers."""
admitted_families() = (GaussianFam, BernoulliLogitFam, PoissonLogFam,
    BinomialLogitFam, NegativeBinomial2Fam, GammaLogFam,
    BernoulliProbitFam, BernoulliCloglogFam, BinomialProbitFam,
    BinomialCloglogFam, BinomialProbFam, BetaLogitFam, CategoricalLogitFam,
    OrderedLogisticFam, OrdinalFam, MultinomialFam, CategoricalFam,
    MvNormalCholeskyFam, MixtureFam, StudentTFam, HurdlePoissonFam,
    ZeroInflatedPoissonFam, InverseGaussianFam, BetaBinomial2Fam, VonMisesFam,
    NegativeBinomialFam, ExponentialLogFam, LogNormalFam, WeibullFam,
    ZeroInflatedBinomialFam, GammaValueFam, WeibullValueFam, BetaShapeFam,
    _ADDITIONAL_LOCATION_SCALE_FAMILIES...)

"""Term kinds the thin layer can lower (ext handshake predicate)."""
admitted_terms() = (InterceptTerm, ContinuousTerm, FactorTerm, OffsetTerm,
    ScanSummandTerm, MatrixTerm,
    ComposedTerm)

"""Assignment functions the thin layer can lower (ext handshake predicate):
scalar/reduction vocabulary plus vector-returning whole-column functions —
the BUILT-IN vocabulary. Beyond it, an `=` definition may call any function
visible in the model's module (functions as values): a data-only call is
evaluated once by [`bind_data`](@ref), any other runs in the generated
kernel."""
admitted_functions() = ASSIGNMENT_FNS

"""Elementwise vocabulary the thin layer can lower in derived columns:
`(dotted operators, dotted math functions)` (ext handshake predicate)."""
admitted_elementwise() = (ELEMENTWISE_OPS, ELEMENTWISE_FNS)

"""
    supports_term(name) -> Bool

Stretch handshake: does the thin layer lower the named term kind yet?
The emitter fails closed on `false` (`:zscale`/`:center`/`:standardize`/
`:protect` until declared here).
"""
supports_term(name::Symbol) = haskey(TERM_NAMES, name)

"""In-graph coefficient-block name for a predictor (`mu` → `mu_coef`)."""
block_name(predictor::Symbol) = Symbol(string(predictor) * "_coef")

_fail(label, msg) = throw(ContractValidationError("[$label] $msg"))

"""
    validate_plan(plan) -> nothing

Defensive thin-side validation of a [`StructuralPlan`](@ref) (R8): every
unknown kind, dangling reference, arity/shape violation, and ordering
failure throws [`ContractValidationError`](@ref) — loud, never silent.
Returns `nothing` on success.
"""
function validate_plan(plan::StructuralPlan)
    validate_structure(plan)
    isbound(plan) && validate_data(plan)
    return nothing
end

"""Structure checks: everything provable without data. Runs on bound and
unbound plans alike (the macro lowering + emitter-AST path call this)."""
function validate_structure(plan::StructuralPlan)
    _validate_name_tables(plan)
    _validate_array_parameters(plan)
    _validate_scans(plan)
    _validate_assignments_structure(plan)
    _validate_vector_structure(plan)
    _validate_parameters(plan)
    _validate_factors(plan)
    _validate_plate_parameters(plan)
    for observation in plan.external_observations
        _validate_external_parameter(plan, observation; observation=true)
    end
    _validate_vector_parameters(plan)
    _validate_integer_supports(plan)
    _validate_topo_order(plan)
    _validate_matrices(plan)
    _validate_predictors(plan)
    _validate_levelmaps(plan)
    _validate_priors(plan)
    _validate_responses(plan)
    return nothing
end

"""Data checks: columns, eltypes, levels, bounds. Requires a bound plan;
[`bind_data`](@ref) runs this after attaching columns."""
function validate_data(plan::StructuralPlan)
    isbound(plan) || throw(ContractValidationError(
        "[bind] validate_data requires a bound plan (bind_data first)"))
    _validate_columns(plan)
    _validate_column_names(plan)
    _validate_array_parameters_data(plan)
    _validate_definitions_data(plan)
    _validate_predictor_columns(plan)
    _validate_levelmaps_data(plan)
    _validate_response_data(plan)
    for r in plan.responses
        _validate_mixture_complement_support(r, plan)
    end
    _validate_plate_parameters_data(plan)
    for s in plan.scans
        _scan_length(plan, s)
    end
    return nothing
end

# A latent plate owns its declared domain; aligned response uses must cover
# their authored indices or obey Julia's broadcast dimensions.
function _validate_plate_parameters_data(plan::StructuralPlan)
    scalarnames = _union_names(plan)
    derivednames = Set{Symbol}(d.name for d in plan.derived)
    for p in plan.plate_parameters
        # A per-cell prior arg that is neither a scalar name nor a derived
        # column must be a bound raw data column (validated now that data is
        # attached); anything else is a genuine unknown name.
        for (k, v) in pairs(p.args)
            v isa Symbol || continue
            # A Categorical cell reads a whole probability vector, which may
            # be a sampled simplex or another model value.
            (v in scalarnames || v in derivednames || haskey(plan.columns, v) ||
                (p.family === :categorical && v in _all_name_set(plan))) ||
                _fail(p.label, "arg $k references unknown name $v")
        end
        p.range === nothing && continue
        if p.range isa Symbol
            # One cell per entry of the iterated column (Julia's
            # `eachindex(v)`), with the column's own domain.
            (haskey(plan.columns, p.range) || _is_derived(plan, p.range) ||
                any(a -> a.name === p.range, plan.assignments)) || _fail(p.label,
                "plate over `eachindex($(p.range))`: `$(p.range)` is not bound or defined")
        end
        # The declaration owns its domain. A reduction or gather may use the
        # whole latent array beside responses with unrelated lengths. Only
        # aligned uses impose observation dimensions, checked below.
        n = _plate_rows(plan, p)
        names = Set{Symbol}([p.name])
        for r in plan.responses
            p.name in _response_reads(plan, r, names; whole_values=true) || continue
            if r.response in plan.indexed_observations
                indices = _response_range_indices(plan, r)
                checkindex(Bool, Base.OneTo(n), indices) || _fail(p.label,
                    "latent vector $(p.name) does not cover the authored " *
                    "response range $(repr(r.range))")
                continue
            end
            m = _response_rows(plan, r)
            (n == m || n == 1 || m == 1) || _fail(p.label,
                "latent vector $(p.name) has $n cells, which cannot broadcast " *
                "with the $m rows of $(r.response)")
        end
    end
    return nothing
end

function _response_uses_predictor(r::LikelihoodSpec, pname::Symbol)
    r.predictor === pname && return true
    pname in r.extra_predictors && return true
    r.scale isa ScalePredictorRef && r.scale.predictor === pname &&
        return true
    r.nu isa ScalePredictorRef && r.nu.predictor === pname &&
        return true
    r.zi isa ScalePredictorRef && r.zi.predictor === pname &&
        return true
    r.discrimination isa ScalePredictorRef &&
        r.discrimination.predictor === pname && return true
    r.discrimination === pname && return true
    # Mixture slots ride dedicated fields (the anchor may name a
    # parameter, and non-anchor component predictors live in the slots).
    pname in r.mixture_locs && return true
    for s in r.mixture_scales
        s isa ScalePredictorRef && s.predictor === pname && return true
    end
    for component in r.mixture_components
        pname in _value_symbols(_mixture_row_arguments(component.args)) && return true
    end
    return false
end

# Once per structure and column names and value types (a range's index
# source is checked by name and type only); shared, callers only test
# membership.
_axis_exempt_columns(plan::StructuralPlan) =
    _structural(() -> _uncached_axis_exempt_columns(plan), plan,
        (:axis_exempt_columns,); columns = :types, fresh = false)

function _uncached_axis_exempt_columns(plan::StructuralPlan)
    managed = Set{Symbol}()
    union!(managed, _mi_managed_columns(plan))
    # Model-level data values (functions as values: a data-only
    # assignment bound at bind, or a data-only definition only used
    # whole) and the raw inputs read only whole carry no observation
    # axis.
    computed = _bound_module_data_names(plan)
    inputs, wholedefs = _bound_model_level_inputs(plan)
    # A derived response read only whole (a caller-owned law's observation)
    # carries no observation axis, exactly like the same value bound as data.
    observed = intersect(Set{Symbol}(_derived_response_names(plan)), wholedefs::Set{Symbol})
    modelvals = union(
        intersect(computed, Set{Symbol}(a.name for a in plan.assignments)),
        intersect(computed, wholedefs::Set{Symbol}), observed, inputs)
    union!(modelvals, (n for n in computed if plan.columns[n] isa Number))
    # The omitted data of an absent derived response: nothing reads it.
    union!(modelvals, (k for (k, v) in plan.columns if _is_absent_raw_source(plan, k, v)))
    # Binding-owned presence masks encode observations, not model dimensions.
    union!(modelvals, (_observed_mask_name(r.response) for r in plan.responses
        if haskey(plan.columns, _observed_mask_name(r.response))))
    union!(modelvals, (_observed_mask_name(s.array) for s in _observed_selections(plan, plan.columns)
        if haskey(plan.columns, _observed_mask_name(s.array))))
    union!(modelvals, (_observed_mask_name(p.name) for p in plan.external_observations
        if haskey(plan.columns, _observed_mask_name(p.name))))
    return modelvals, managed
end

# ── Observation axes ─────────────────────────────────────────────────
# A statement broadcasts over the columns it reads (standard Julia), so
# the rows one observation statement reads need not be the rows another
# reads: `y1 .~ Normal.(b0 .* x1, s)` over 4 rows beside `y2 .~
# Poisson.(exp.(b0 .* x2))` over 3. Responses that read a common
# per-observation column share an axis. When every per-observation column
# has the same rows there is one axis, `n_obs`, and nothing below runs
# (plans bind exactly as before); otherwise each column has the rows of
# the one axis that reads it, and `n_obs` is the total observed rows (the
# kernel-plate precedent: total likelihood lanes).

"""Plan slots whose dimensions resolve from their authored inputs or uses.
New slots must establish the same property before joining this list.
`named_values`, `cell_priors`, `cell_latents`, `cell_geometries` and
`number_arguments` only name existing nodes, so they have their dimensions.
Scalar density `factors` read their definitions and arguments, never an
observation count, and contribute once irrespective of response axes."""
const _MULTI_AXIS_SLOTS = (:responses, :predictors, :population_priors,
    :parameters, :assignments, :derived, :columns, :n_obs, :roles,
    :levelmaps, :vector_parameters, :submodel_scopes, :conditioned,
    :plate_parameters, :scans,
    :matrices,
    :array_parameters, :indexed_observations, :external_observations,
    :cell_broadcasts, :named_values, :factors, :cell_priors, :frozen,
    :cell_latents, :cell_geometries, :data_values, :draw_source, :documentation, :marginalized_integers, :nested_broadcasts,
    :number_arguments, :observation_names)

# Observation-shaped values and their data dependencies. Parameters sized
# by levels or coefficient width are shared values, so their priors do not
# join observation axes. A basis or matrix does carry rows and must expose
# its inputs through the same dependency walk.
function _observation_nodes(plan::StructuralPlan)
    nodes = Dict{Symbol,Any}()
    for p in plan.predictors
        nodes[p.name] = p
    end
    for d in plan.derived
        nodes[d.name] = d.expr
    end
    for a in plan.assignments
        nodes[a.name] = a.expr
    end
    for m in plan.matrices
        nodes[m.name] = m.columns
    end
    for p in plan.plate_parameters
        # The iterator determines the latent array's extent. Prior inputs
        # affect its density, but do not join a consuming response's axis.
        nodes[p.name] = p.range
    end
    for s in plan.scans, state in s.states
        nodes[state] = s.hi
    end
    for p in plan.array_parameters
        # An axes(X, 1) vector has X's rows. Width- and level-sized
        # coefficient arrays stay shared values rather than joining axes.
        length(p.dims) == 1 || continue
        d = only(p.dims)
        _is_axis_dim(d) && d.args[3] == 1 || continue
        nodes[p.name] = (d.args[2], p.args)
    end
    return nodes
end

"""Per-observation columns (of `perobs`) a response reads: the names its
own fields hold, then — transitively — the names every predictor, derived
column and definition among them holds. A gather's source and a reduction's
argument are whole reads, never aligned ones. `whole_values=true` also
follows composed expressions for latent-domain validation. Once per
structure: it reads the plan's fields and the names it is given, never a
column."""
_response_reads(plan::StructuralPlan, r, perobs::Set{Symbol};
        whole_values::Bool = false, stop::Set{Symbol} = Set{Symbol}()) =
    _structural_set(plan, (:response_reads, r, _names_id(plan, perobs), whole_values,
            _names_id(plan, stop)); columns = :none) do
        _uncached_response_reads(plan, r, perobs; whole_values, stop)
    end

function _uncached_response_reads(plan::StructuralPlan, r,
        perobs::Set{Symbol}; whole_values::Bool=false,
        stop::Set{Symbol}=Set{Symbol}())
    nodes = _observation_nodes(plan)
    cands = union(perobs, keys(nodes))
    function record_reads(x)
        free = copy(cands)
        _drop_held_names!(free, x)
        return setdiff(cands, free)
    end
    function held(x)
        if x isa Expr
            whole, aligned = Set{Symbol}(), Set{Symbol}()
            # A gather and a reduction consume their source whole.
            # Module-call arguments also carry their own axes rather than
            # the result's axis.
            _classify_reads!(whole, aligned, x, cands, false)
            return aligned
        end
        return record_reads(x)
    end
    # A composed term's columns are dependency metadata, not aligned reads.
    # Follow its mathematical expression so reductions and gathers retain
    # their own domains, even when nested under predictor records.
    held(x::TermSpec) = !whole_values ? record_reads(x) :
        x.kind === ComposedTerm ? held(x.options.tree) :
            union(held(x.columns), held(x.options))
    held(x::PredictorSpec) = whole_values ?
        reduce(union, (held(t) for t in x.terms); init=Set{Symbol}()) : record_reads(x)
    held(x::Tuple) = whole_values ?
        reduce(union, (held(v) for v in x); init=Set{Symbol}()) : record_reads(x)
    reads = Set{Symbol}()
    seen = Set{Symbol}()
    queue = collect(held(r isa LikelihoodSpec ? _observation_fields(r) : r))
    while !isempty(queue)
        s = pop!(queue)
        _symbol_in(s, seen) && continue
        push!(seen, s)
        _symbol_in(s, perobs) && push!(reads, s)
        _symbol_haskey(nodes, s) && !(_symbol_in(s, stop)) && append!(queue, held(nodes[s]))
    end
    return reads
end

# Structured constructors keep their established row-domain contract. Ordinary
# elementwise responses use Julia broadcast axes, including singleton dimensions.
function _uses_structured_observation_axes(plan::StructuralPlan)
    any(r -> r.mi_jobs !== nothing, plan.responses) && return true
    !isempty(plan.plate_parameters) && !any(r -> r.range isa Expr, plan.responses) && return true
    return any(f -> !isempty(getfield(plan, f)),
        (:scans, :matrices))
end

"""Observation axes of a plan whose `columns` are bound: `nothing` when
every response column has the same rows (one axis — `n_obs`; any other
column validates against it), otherwise `(; rows, total)` with `rows`
mapping each per-observation column to the rows of the axis that reads it
and `total` the observed rows summed over axes. Fails when the plan fills
a slot outside [`_MULTI_AXIS_SLOTS`](@ref), when the columns one axis
reads differ in rows, or when no observation statement reads a column."""
function _structured_observation_axes(plan::StructuralPlan)
    isempty(plan.responses) && return nothing
    modelvals, managed = _axis_exempt_columns(plan)
    # The vectors and matrices with an observation axis: once per structure
    # and column names and value types.
    perobs = _structural_set(plan, (:observation_columns,); columns = :types) do
        mi_managed = _mi_managed_columns(plan)
        Set{Symbol}(k for (k, v) in plan.columns
            if k ∉ modelvals && k ∉ mi_managed &&
                v isa Union{AbstractVector,AbstractMatrix})
    end
    resps = [r.response for r in plan.responses]
    all(r -> haskey(plan.columns, r.response), plan.responses) || return nothing
    rows = Dict{Symbol,Int}(c => _column_nrows(plan.columns[c]) for c in perobs)
    response_rows = [_structured_response_rows(plan, r) for r in plan.responses]
    length(unique(response_rows)) <= 1 && return nothing
    lens = join(sort!(unique(response_rows)), ", ")
    for f in fieldnames(StructuralPlan)
        f in _MULTI_AXIS_SLOTS && continue
        isempty(getfield(plan, f)) || _fail(:plan, "the responses " *
            "observe $lens rows (several observation axes), and `$f` " *
            "reads or sizes by a single observation axis — `$f` beside " *
            "several observation axes is not built yet")
    end
    reads = [_response_reads(plan, r, perobs) for r in plan.responses]
    # A kernel-managed column used by an ordinary response also has to
    # agree with that response's rows. Other kernel columns keep their
    # own subject/time or schedule validation.
    filter!(c -> c ∉ managed || any(cs -> c in cs, reads), perobs)
    # Union-find: responses reading a common column share an axis.
    link = collect(eachindex(reads))
    root(i) = link[i] == i ? i : (link[i] = root(link[i]))
    owner = Dict{Symbol,Int}()
    for (i, rd) in enumerate(reads), c in rd
        link[root(i)] = root(get!(owner, c::Symbol, i))
    end
    axisrows = Dict{Symbol,Int}()
    total = 0
    for i in eachindex(reads)
        root(i) == i || continue
        members = [j for j in eachindex(reads) if root(j) == i]
        resp = resps[first(members)]
        n = response_rows[first(members)]
        total += n
        for j in members
            response_rows[j] == n || _fail(resps[j], "column length " *
                "$(response_rows[j]) ≠ the $n rows of $resp, which an " *
                "observation statement reads beside it (one observation axis)")
        end
        for j in members, c in sort!(collect(reads[j]))
            rows[c::Symbol] == n || _fail(c, "column length $(rows[c::Symbol]) ≠ the $n " *
                "rows of $resp, which an observation statement reads " *
                "beside it (one observation axis)")
            axisrows[c] = n
        end
    end
    for c in sort!(collect(perobs))
        _symbol_haskey(axisrows, c) || _fail(c, "column $c has $(rows[c::Symbol]) rows, " *
            "but the responses observe $lens rows (several observation " *
            "axes) and no observation statement reads $c, so it has no axis")
    end
    return (; rows = axisrows, total)
end

function _validate_response_range_expr(r::LikelihoodSpec)
    ex = r.range
    ex isa Expr || return nothing
    Meta.isexpr(ex, :ref) && length(ex.args) >= 2 && ex.args[1] === r.response ||
        _fail(r.label, "response range must retain its indexed response expression")
    index = ex.args[2]
    valid = index === :(:) ||
        (Meta.isexpr(index, :call, 3) && index.args[1] === :(:)) ||
        (Meta.isexpr(index, :call, 2) && index.args[1] === :eachindex && index.args[2] isa Symbol) ||
        (Meta.isexpr(index, :call, 3) && index.args[1] === :axes && index.args[2] isa Symbol &&
            index.args[3] isa Integer && !(index.args[3] isa Bool) && index.args[3] >= 1)
    valid || _fail(r.label, "response range uses a:b, eachindex(v), axes(v, d), or :")
    all(i -> i isa Integer && !(i isa Bool) && i >= 1, ex.args[3:end]) ||
        _fail(r.label, "response trailing indices must be positive literal integers")
    r.mi_jobs === nothing || _fail(r.label, "dynamic index ranges beside packed mi rows are not built yet")
    return nothing
end

_response_range_source(r::LikelihoodSpec) = r.range.args[2] === :(:) ?
    r.response : r.range.args[2].args[1] === :(:) ? r.response : r.range.args[2].args[2]

# `@plate for i in a:b` (`1:3`, `1:N`): the selected indices are written in
# the source or read from data, never from the response.
_authored_response_range(r::LikelihoodSpec) = r.range isa Expr &&
    Meta.isexpr(r.range.args[2], :call, 3) && r.range.args[2].args[1] === :(:)

# A loop over the response's own indices (`@plate for i in eachindex(y)`,
# `axes(y, 1)`, `y[:]`) selects them at binding, from `y` when it is supplied
# and from its sized stand-in when it is absent. The program then reads no
# response to select its other operands, so one program serves a fitted
# binding and a predictive one without `y`.
_response_range_input(label::Symbol) = Symbol("_rkppl_range_", label)
function _response_indexed_range(r::LikelihoodSpec)
    r.range isa Expr || return false
    index = r.range.args[2]
    index === :(:) && return true
    return Meta.isexpr(index, :call) && _symbol_in(index.args[1], (:eachindex, :axes)) &&
        index.args[2] === r.response
end

function _bind_response_range_indices!(plan::StructuralPlan, columns)
    for r in plan.responses
        _response_indexed_range(r) && haskey(columns, r.response) || continue
        input = _response_range_input(r.label)
        haskey(columns, input) && _fail(r.label, "internal input $input " *
            "holds the observation loop's indices — drop it from bind_data")
        columns[input] = collect(Int, _response_range_indices(columns, r))
    end
    return columns
end

_response_range_indices(plan::StructuralPlan, r::LikelihoodSpec) =
    _response_range_indices(plan.columns, r)

function _response_range_indices(columns::AbstractDict, r::LikelihoodSpec)
    _validate_response_range_expr(r)
    source = _response_range_source(r)
    _symbol_haskey(columns, source) || _fail(r.label, "response index source $source is not bound")
    value = columns[source::Symbol]
    value isa AbstractArray || _fail(r.label, "response index source $source must be an array")
    index = r.range.args[2]
    if index isa Expr && index.args[1] === :(:)
        lookup = name -> haskey(columns, name) ? columns[name] :
            _fail(r.label, "response range input $name is not bound as data")
        return _eval_value_expr(index, lookup, r.label)
    end
    return _response_column_axis(value, index)
end

# Bound columns have arbitrary array types. Inferring this query once for any
# value keeps their generic `eachindex`/`axes` methods out of the lowering
# code's compiled dependencies, which other packages' array methods would
# otherwise invalidate.
Base.@nospecializeinfer _response_column_axis(@nospecialize(value), @nospecialize(index)) =
    index === :(:) || index.args[1] === :eachindex ? eachindex(value) :
        axes(value, index.args[3])

function _selected_response_column(plan::StructuralPlan, r::LikelihoodSpec)
    indices = _response_range_indices(plan, r)
    value = _observation_column(plan.columns, r.response, r.label, "response")
    # An empty authored loop performs no indexed read, including a
    # trailing dimension that contains no element.
    isempty(indices) && r.response in plan.indexed_observations && return eltype(value)[]
    trailing = r.range.args[3:end]
    checkbounds(Bool, value, indices, trailing...) ||
        _fail(r.label, "response slice $(repr(r.range)) indexes outside $(size(value))")
    return getindex(value, indices, trailing...)
end

function _indexed_operand_axes(plan::StructuralPlan, r::LikelihoodSpec, col, design)
    indices = _response_range_indices(plan, r)
    value = plan.columns[col]
    isempty(indices) && return (Base.OneTo(0),)
    valid = design ? checkbounds(Bool, value, indices, Colon()) : checkbounds(Bool, value, indices)
    valid || _fail(r.label, "indexed operand $col does not cover the authored response range")
    return (Base.OneTo(length(indices)),)
end

# A selected plate result already holds values in the authored index order.
# Its positions must not be indexed a second time by the original indices.
# A predictor over one such column keeps that order under any link: the link
# is applied to each entry.
function _selected_cell_value(plan::StructuralPlan, r::LikelihoodSpec, value::Symbol)
    d = findfirst(d -> d.name === value, plan.derived)
    d !== nothing && _authored_spelling(_selected_plate_indices(plan.derived[d].expr)) ==
        r.range.args[2] && return true
    i = findfirst(p -> p.name === value, plan.predictors)
    i === nothing && return false
    p = plan.predictors[i]
    length(p.terms) == 1 && p.terms[1].kind === OffsetTerm || return false
    d = findfirst(d -> d.name === only(p.terms[1].columns), plan.derived)
    return d !== nothing && _authored_spelling(
        _selected_plate_indices(plan.derived[d].expr)) == r.range.args[2]
end

function _response_slot_column(plan, r, name, what;
        value = _observation_column(plan.columns, name, r.label, what))
    if r.range isa Expr
        if name === r.response
            value = _selected_response_column(plan, r)
        elseif r.response in plan.indexed_observations && !_selected_cell_value(plan, r, name)
            indices = _response_range_indices(plan, r)
            checkbounds(Bool, value, indices) || _fail(r.label,
                "$what $name does not cover the authored response range")
            value = value[indices]
        end
    end
    mask = _response_observed_mask(plan, r)
    mask === nothing && return value
    # Validate only observation lanes. Singleton operands retain ordinary
    # broadcasting; dimensions and parameter extents still use the full data.
    lanes = broadcast((v, present) -> (v, present), value, mask)
    return first.(lanes)[last.(lanes)]
end

# ── Observed selections ──────────────────────────────────────────────
# A response slice, explicit loop or data-indexed gather observes precisely
# its selected values. Missing entries among them are skipped automatically.
# A selection is a response range (a plate's `y[2:6]` or `y[axes(y, 2)]`,
# `y[i, 1]`, `y[eachindex(x)]`) or a statement's data-indexed left-hand
# side (`y[rows] .~ …`, which `_indexed_observation_definitions` rewrites
# into an observed gather). A definition the author wrote, such as a lag,
# is ordinary data use, not a selection.
const _OBSERVED_GATHER_PREFIX = "_rkppl_observed_"
_observed_mask_name(name::Symbol) = Symbol(:_rkppl_present_, name)

function _response_observed_mask(plan, r)
    mask = get(plan.columns, _observed_mask_name(r.response), nothing)
    mask === nothing && return nothing
    r.range isa Expr || return mask
    indices = _response_range_indices(plan, r)
    return mask[indices, r.range.args[3:end]...]
end

_has_observed_response(plan, r) =
    !haskey(plan.columns, _observed_mask_name(r.response)) ||
        any(plan.columns[_observed_mask_name(r.response)])

function _observed_selections(plan::StructuralPlan, columns::AbstractDict)
    gathers = _derived_exprs(plan)
    out = NamedTuple{(:array, :label, :index, :kernel),Tuple{Symbol,Symbol,Tuple,Bool}}[]
    for r in plan.responses
        r.mi_jobs === nothing || continue
        if r.range isa Expr
            get(columns, r.response, nothing) isa AbstractArray || continue
            index = (_response_range_indices(columns, r), r.range.args[3:end]...)
            push!(out, (; array = r.response, label = r.label, index, kernel = true))
        elseif startswith(string(r.response), _OBSERVED_GATHER_PREFIX)
            ex = get(gathers, r.response, nothing)
            Meta.isexpr(ex, :ref, 2) && get(columns, ex.args[1], nothing) isa AbstractArray ||
                continue
            i = ex.args[2]
            index = i isa Symbol ? get(columns, i, nothing) :
                _literal_row_range(i) ? (i.args[2]:i.args[3]) : nothing
            index isa AbstractArray || continue
            push!(out, (; array = ex.args[1], label = r.label, index = (index,), kernel = false))
        end
    end
    return out
end

const _SHAPE_READS = (:axes, :eachindex, :size, :length)
_is_shape_read(ex) = Meta.isexpr(ex, :call) && !isempty(ex.args) &&
    (_symbol_in(ex.args[1], _SHAPE_READS) || (ex.args[1] isa GlobalRef &&
        ex.args[1].mod === Base && _symbol_in(ex.args[1].name, _SHAPE_READS)))

# A column read only through its own selections: no other plan value
# names it. Shape reads (`axes(y, 1)` iterators, index sources) contribute
# axes, not values.
# A read that states what an absent entry is: the response's presence, or
# its values with each absent entry filled (`_rkppl_presence(y)`,
# `_rkppl_fill_missing(y, filler)`; a marginalized recurrence's filter).
_is_presence_read(x) = Meta.isexpr(x, :call) && length(x.args) >= 2 &&
    any(f -> x.args[1] === f || x.args[1] == GlobalRef(@__MODULE__, nameof(f)),
        (_rkppl_presence, _rkppl_fill_missing))

function _read_only_by_selection(plan::StructuralPlan, name::Symbol)
    found = false
    function visit(x)
        found && return nothing
        if x === name
            found = true
        elseif x isa VectorAssignmentSpec &&
                startswith(string(x.name), _OBSERVED_GATHER_PREFIX)
            # The observation gather selects owned response values and
            # their presence mask; it is not a separate model-value read.
            return nothing
        elseif _is_shape_read(x) || _is_presence_read(x)
            return nothing
        elseif x isa Expr
            foreach(visit, x.args)
        elseif x isa QuoteNode
            visit(x.value)
        elseif x isa Union{AbstractArray,Tuple,NamedTuple,AbstractSet,Pair}
            foreach(visit, x)
        elseif x isa AbstractDict
            foreach(p -> (visit(first(p)); visit(last(p))), x)
        elseif isstructtype(typeof(x)) && parentmodule(typeof(x)) === @__MODULE__
            for f in fieldnames(typeof(x))
                isdefined(x, f) && visit(getfield(x, f))
            end
        end
        return nothing
    end
    for f in fieldnames(StructuralPlan)
        f in (:columns, :roles, :n_obs, :submodel_scopes, :responses, :external_observations,
            :indexed_observations, :cell_broadcasts, :frozen, :data_values, :draw_source, :documentation,
            :number_arguments, :observation_names) && continue
        visit(getfield(plan, f))
    end
    for r in plan.responses, f in fieldnames(LikelihoodSpec)
        f === :range && continue
        r.response === name && f in (:response, :label) && continue
        visit(getfield(r, f))
    end
    # A caller-owned law's own observation (`y .~ Categorical(p)`, or its
    # selection `y[eachindex(y)]`) reads the array as that law's events.
    for p in plan.external_observations
        p.name === name || (visit(p); continue)
        for (k, v) in pairs(p.args)
            k === :observation || visit(v)
        end
    end
    return !found
end

# The element type of a response port whose values carry none (all missing,
# or absent): counts and categories require an integer port; continuous
# responses use Float64.
_valueless_response_eltype(r::LikelihoodSpec) =
    _is_bernoulli_family(r.family) || _is_binomial_family(r.family) ||
        _is_ordered_family(r.family) || r.family in
        (PoissonLogFam, NegativeBinomial2Fam, NegativeBinomialFam,
         HurdlePoissonFam, ZeroInflatedPoissonFam, CategoricalFam,
         CategoricalLogitFam, MultinomialFam) ? Int : Float64

# ── Absent observations ──────────────────────────────────────────────
# A binding that supplies no value for an observation (a response, or a
# conditioned declaration) binds it ABSENT: the program is the one a
# binding with that value generates, and every query leaves the value out
# of its inputs, so a query that reads it is refused. Its stand-in carries
# only the type and shape the program needs; reading an element names the
# observation. A data-only definition reading an absent value is absent too.
struct AbsentObservationError <: Exception
    name::Symbol
end
Base.showerror(io::IO, e::AbsentObservationError) = print(io,
    "AbsentObservationError: `$(e.name)` is absent in this binding (no value ",
    "was supplied for it), so nothing that reads its values can be evaluated. ",
    "Supply `$(e.name)`, or evaluate values that do not read it.")

struct _AbsentArray{T,N} <: AbstractArray{T,N}
    name::Symbol        # the absent observation this value comes from
    dims::NTuple{N,Int}
    elements::Union{Nothing,Array} # nested type/shape descriptors, never values
end
_AbsentArray{T,N}(name::Symbol, dims::NTuple{N,Int}) where {T,N} =
    _AbsentArray{T,N}(name, dims, nothing)
struct _AbsentNumber{T<:Real} <: Real
    name::Symbol
end
# A response holding one array per index (`y[i] .~ D.(…)` cells), absent:
# each index's cell is an absent array of that cell's shape.
struct _AbsentCells{A<:AbstractArray} <: AbstractVector{A}
    name::Symbol
    cells::Vector{Tuple{Vararg{Int}}}
end
const _Absent = Union{_AbsentArray,_AbsentNumber,_AbsentCells}

Base.size(c::_AbsentCells) = (length(c.cells),)
Base.getindex(c::_AbsentCells{A}, i::Int) where {A} =
    _AbsentArray{eltype(A),ndims(A)}(c.name, c.cells[i])
function Base.getindex(c::_AbsentCells{A}, I...) where {A}
    J = to_indices(c, I)
    only(J) isa Integer && return c[only(J)]
    return _AbsentCells{A}(c.name, c.cells[only(J)])
end
Base.show(io::IO, c::_AbsentCells{A}) where {A} = print(io, "absent `", c.name,
    "` (", length(c.cells), " cells of ", A, ")")
Base.show(io::IO, ::MIME"text/plain", c::_AbsentCells) = show(io, c)
_absent_cells(name::Symbol, ::Type{A}, cells) where {A<:AbstractArray} =
    _AbsentCells{A}(name, Tuple{Vararg{Int}}[Tuple(d) for d in cells])

Base.size(a::_AbsentArray) = a.dims
Base.IndexStyle(::Type{<:_AbsentArray}) = IndexCartesian()
function Base.getindex(a::_AbsentArray{T,N}, I::Vararg{Int,N}) where {T,N}
    a.elements === nothing && throw(AbsentObservationError(a.name))
    return _frozen_input_stub(a.name, a.elements[I...])
end
# Slicing reads no element: a selection of an absent value is absent, with
# the selection's shape (an `@plate` observation measures its rows this way).
function Base.getindex(a::_AbsentArray{T}, I...) where {T}
    J = to_indices(a, I)
    if all(j -> j isa Integer, J)
        a.elements === nothing && throw(AbsentObservationError(a.name))
        return _frozen_input_stub(a.name, a.elements[J...])
    end
    dims = map(length, Base.index_shape(J...))
    elements = a.elements === nothing ? nothing : a.elements[J...]
    return _AbsentArray{T,length(dims)}(a.name, dims, elements)
end
Base.show(io::IO, a::_AbsentArray) = print(io, "absent `", a.name, "` (",
    join(a.dims, "×"), " ", eltype(a), ")")
Base.show(io::IO, ::MIME"text/plain", a::_AbsentArray) = show(io, a)
Base.convert(::Type{S}, x::_AbsentNumber) where {S<:Number} =
    throw(AbsentObservationError(x.name))
Base.convert(::Type{_AbsentNumber{T}}, x::_AbsentNumber{T}) where {T} = x
Base.promote_rule(::Type{_AbsentNumber{T}}, ::Type{S}) where {T,S<:Number} =
    promote_type(T, S)
Base.show(io::IO, x::_AbsentNumber{T}) where {T} =
    print(io, "absent `", x.name, "` (", T, ")")

# The type of the value an input holds: an absent number stands for a value
# of its type parameter.
_value_type(v) = typeof(v)
_value_type(::_AbsentNumber{T}) where {T} = T

# Reading a conditioned scalar must refuse absence before a downstream law
# dispatches on its concrete numeric type (for example an integer count).
@inline _conditioned_scalar_value(x) = x
@inline _conditioned_scalar_value(x::_AbsentNumber) =
    throw(AbsentObservationError(x.name))

_absent_like(name::Symbol, ::Type{T}, dims::Tuple) where {T} =
    _AbsentArray{T,length(dims)}(name, dims)
_absent_like(name::Symbol, ::Type{T}, ::Tuple{}) where {T<:Real} = _AbsentNumber{T}(name)
_absent_source(x::_Absent) = x.name

"""The values of `plan` bound absent (names of their inputs)."""
_absent_inputs(plan::StructuralPlan) =
    sort!([k for (k, v) in plan.columns if v isa _Absent])
"""The observations `plan` binds absent, as their authors named them."""
_absent_observations(plan::StructuralPlan) =
    sort!(unique!([_absent_source(v) for v in values(plan.columns) if v isa _Absent]))

# An absent value never reaches a value check: binding validates only the
# values a caller supplied.
_supplied(x) = !(x isa _Absent)

# The observation names `plan` reads from data that `columns` does not
# supply, as the absent stand-ins binding starts from: responses (with a
# Multinomial's count columns and a joint response's outcomes) and the
# observed values of conditioned declarations. A response's stand-in is
# provisional (one cell); `_size_absent_responses!` gives it the shape of
# the operands it broadcasts with, once those are bound.
function _absent_observations!(plan::StructuralPlan, columns::AbstractDict)
    derived = Set{Symbol}(_derived_response_names(plan))
    defined = _defined_names(plan)
    for r in plan.responses, nm in (r.response, r.count_columns..., r.extra_responses...)
        (haskey(columns, nm) || nm in derived || nm in defined) && continue
        if nm === r.response && _joint_matrix_outcomes(r)
            w = something(_joint_structural_width(r), 1)
            columns[nm] = _absent_like(nm, Float64, (1, w))
        else
            columns[nm] = _absent_like(nm, _valueless_response_eltype(r), (1,))
        end
    end
    # A caller-owned law's observation (`y .~ LogDensity.(f, …)`) is absent
    # the same way.
    for p in plan.external_observations, nm in _external_observation_names(p)
        (haskey(columns, nm) || nm in derived || nm in defined) && continue
        columns[nm] = _absent_like(nm, Float64, (1,))
    end
    for name in _conditioned_inputs(plan)
        input = _conditioned_input(name)
        (haskey(columns, name) || haskey(columns, input)) && continue
        columns[name] = _absent_conditioned_value(plan, name)
    end
    return columns
end

# A derived response (`y = gather(yraw, rows)`, then observed) whose value
# reads data the binding omits is absent too, when only observed derived
# responses read those data, through definitions only they read: that data
# is the observation's value, so a design that omits it omits the
# observation, as one omitting a response bound as data does. The response
# binds as an absent response (sized by `_size_absent_responses!`), and each
# omitted source as an absent value of the observation it supplies, typed as
# in the binding being rebound: the program declares every input, and
# nothing reads this one. A source another value reads stays required, and
# an omitted one fails as before. Internal inputs (`_rkppl_…`) bind later.
function _absent_derived_responses!(plan::StructuralPlan, columns::AbstractDict,
        frozen::FrozenValues)
    derived = _derived_response_names(plan)
    isempty(derived) && return columns
    known = _all_name_set(plan)
    orders = _definition_read_orders(plan, _sorted_names(keys(frozen.values)))
    omitted = Dict{Symbol,Vector{Symbol}}()
    for y in derived
        haskey(columns, y) && continue
        sources = Symbol[s for s in orders[y] if !_symbol_in(s, known) && !_symbol_haskey(columns, s) &&
            Base.isidentifier(s) && !startswith(String(s), "_rkppl_")]
        isempty(sources) || (omitted[y] = sources)
    end
    isempty(omitted) && return columns
    live = _live_names(plan, Set{Symbol}(keys(omitted)),
        Set{Symbol}(s for sources in values(omitted) for s in sources))
    eltypes = Dict{Symbol,Type}(r.response => _valueless_response_eltype(r)
        for r in plan.responses)
    for y in sort!(collect(keys(omitted)))
        any(in(live), omitted[y]) && continue
        columns[y] = _absent_like(y, get(eltypes, y, Float64), (1,))
        for s in omitted[y]
            haskey(columns, s) && continue
            old = get(plan.columns, s, nothing)
            columns[s] = _frozen_input_stub(y, old === nothing ?
                (type = Vector{Float64}, size = (0,)) : _frozen_input_info(old))
        end
    end
    return columns
end

# An omitted source `_absent_derived_responses!` bound absent.
_is_absent_raw_source(plan::StructuralPlan, k::Symbol, v) = v isa _Absent &&
    _absent_source(v) !== k && k ∉ _defined_names(plan) &&
    _absent_source(v) in _derived_response_names(plan)

function _absent_conditioned_value(plan::StructuralPlan, name::Symbol)
    for p in plan.parameters
        p.name === name || continue
        previous = get(plan.columns, _conditioned_input(name), nothing)
        previous isa Real && return _absent_like(name, _value_type(previous), ())
        return _absent_like(name, p.family in (:binomial, :poisson, :bernoulli, :categorical, :discrete_uniform) ?
            Int : Float64, ())
    end
    # Array declarations take their declared extents once data are bound.
    return _absent_like(name, Float64, (1,))
end

function _size_absent_conditioned_arrays!(plan::StructuralPlan)
    dims(p::ArrayParameter) = Tuple(_array_dims(plan, p))
    dims(p::VectorParameter) = (p.size,)
    dims(p::PlateParameter) = (_plate_rows(plan, p),)
    inputs = _structural(plan, (:conditioned_array_inputs,); columns = :none,
            fresh = false) do
        Any[p => _conditioned_input(p.name) for ps in (plan.array_parameters,
            plan.vector_parameters, plan.plate_parameters) for p in ps]
    end
    for (p, input) in inputs
        v = get(plan.columns, input, nothing)
        v isa _AbsentArray || continue
        plan.columns[input] = _absent_like(p.name, eltype(v), dims(p))
    end
    return plan
end

# Each absent response takes the broadcast shape of the operands it reads
# per observation (an `@plate` observation: the operands its cells read),
# exactly the shape its value would need; a response reading none keeps
# one cell. Rows are not part of the program, so any shape the operands
# admit generates it.
function _size_absent_responses!(plan::StructuralPlan, columns::AbstractDict)
    absent = Set{Symbol}(k for (k, v) in columns if v isa _AbsentArray && v.name === k)
    isempty(absent) && return columns
    axis_plan = _with(plan; columns = Dict{Symbol,ColumnData}(columns))
    perobs = _structural_set(axis_plan, (:absent_response_operands,); columns = :types,
            fresh = false) do
        modelvals, managed = _axis_exempt_columns(axis_plan)
        Set{Symbol}(k for (k, v) in axis_plan.columns
            if k ∉ modelvals && k ∉ managed && v isa AbstractArray && !(v isa _Absent))
    end
    designs = _observation_design_columns(axis_plan)
    # Retained plates capture their inputs whole. Their result still has
    # one cell per iterator index, so use that domain rather than walking
    # through the cell's shared captures as aligned observation operands.
    plate_axes = Dict{Symbol,Tuple}()
    over_absent = Any[]
    for d in _definitions(axis_plan)
        indices = _selected_plate_indices(d.expr)
        indices === nothing && continue
        # An absent response still has a provisional singleton stand-in;
        # it is not independent evidence of a plate's domain.
        if Meta.isexpr(indices, :call) && length(indices.args) >= 2 &&
                get(columns, indices.args[2], nothing) isa _Absent
            push!(over_absent, d)
            continue
        end
        ax = _OS.value_axes(_value_metadata(axis_plan, d.expr, Set([d.name]);
            data_axes = true))
        ax === nothing || (plate_axes[d.name] = ax)
    end
    # A `@scan` carried array holds one entry per step up to its bound, which
    # bound data supply (`for t in 2:n`), so a response it locates (`m =
    # level .+ state; y .~ Normal.(m, s)`) has those rows, as in the fit
    # (snag rkppl-response-a-0d9dd693). A bound the binding does not supply
    # (the observed array's length) or leaves absent is no evidence of them.
    for s in axis_plan.scans
        _scan_length_bound(axis_plan, s) || continue
        s.hi isa Symbol && axis_plan.columns[s.hi] isa _Absent && continue
        T = _scan_length(axis_plan, s)
        for a in s.states
            plate_axes[a] = (Base.OneTo(T),)
        end
    end
    # A plate over the absent response's own indices (`@plate for i in
    # eachindex(y)`) gathers at them what another plate, a scan or the data
    # hold per index (`loc[i]`), so it has their indices, as the response
    # it observes does (snag rkppl-caller-law-f0096ff4).
    for d in over_absent
        ax = _plate_domain_over_absent(d.expr, plate_axes, columns)
        ax === nothing || (plate_axes[d.name] = ax)
    end
    plates = Set(keys(plate_axes))
    operands = union(perobs, plates)
    for r in plan.responses
        names = filter(in(absent), [r.response, r.count_columns..., r.extra_responses...])
        isempty(names) && continue
        shape = ()
        for c in sort!(collect(_response_reads(axis_plan, _with(r; range = nothing),
                operands; stop = plates)))
            ax = haskey(plate_axes, c) ? plate_axes[c] :
                (c in designs || (_joint_matrix_means(r) && c === r.predictor &&
                    columns[c] isa AbstractMatrix)) ?
                    (axes(columns[c], 1),) : axes(columns[c])
            shape = try
                Base.Broadcast.broadcast_shape(shape, ax)
            catch e
                e isa DimensionMismatch || rethrow()
                _fail(c, "column shape $(map(length, ax)) is not broadcast-" *
                    "compatible with the other operands of the absent response " *
                    "$(r.response): " * sprint(showerror, e))
            end
        end
        # A law argument whose rows the data decide without any per-
        # observation column, such as a design matrix times declared
        # coefficients (`Normal.(X * b, s)`: `size(X, 1)` rows), gives the
        # response those rows, as broadcasting it does when `y` is supplied
        # (snag rkppl-absent-res-61909bf1).
        for (c, ax) in _absent_law_rows(axis_plan, r)
            shape = try
                Base.Broadcast.broadcast_shape(shape, ax)
            catch e
                e isa DimensionMismatch || rethrow()
                _fail(c, "this law argument of the absent response " *
                    "$(r.response) has $(length(only(ax))) rows, which do not " *
                    "broadcast with its other operands: " * sprint(showerror, e))
            end
        end
        dims = isempty(shape) ? (1,) : map(length, shape)
        # An `@plate` loop over another array (`y[eachindex(x)]`) or over an
        # authored range (`1:N`, `2:4`) selects its cells from the response:
        # the stand-in covers them. The range's bounds are source literals or
        # bound data, so they are known without the response.
        if r.range isa Expr && (_authored_response_range(r) ||
                _response_range_source(r) !== r.response &&
                get(columns, _response_range_source(r), nothing) isa AbstractArray)
            rows = _response_range_indices(columns, r)
            # An empty selection supplies zero indices when no independent
            # operand sets an outer extent. The singleton is only a fallback.
            dims = (max(isempty(shape) ? 0 : first(dims), maximum(rows; init = 0)),
                Base.tail(dims)...)
        end
        cells = _ranked_absent_cells(plan, r.response,
            _absent_cell_shapes(plan, columns, r.response), first(dims),
            () -> _computed_cell_rank(axis_plan, r))
        for nm in names
            old = columns[nm]
            # A joint response's outcomes and a Multinomial's counts are
            # columns of the observation rows. A matrix joint outcome keeps
            # two axes (observation rows × factor width).
            if nm === r.response && _joint_matrix_outcomes(r)
                w = _joint_absent_width(axis_plan, r)
                columns[nm] = _absent_like(nm, eltype(old), (first(dims), w))
            else
                columns[nm] = cells === nothing ? _absent_like(nm, eltype(old), dims) :
                    _absent_cells(nm, Array{eltype(old),_absent_cell_rank(cells)}, cells)
            end
        end
    end
    # A caller-owned law broadcasts over its own arguments, so only a dotted
    # `@plate` cell (`y[i] .~ LogDensity.(f, loc[i], s)`) observes one array
    # per index. Its cells take their rank as a family's cell does; with no
    # per-index data, there is one cell per index of the values the cell
    # reads per index.
    for p in plan.external_observations, nm in _external_observation_names(p)
        nm in absent && haskey(plan.cell_broadcasts, nm) || continue
        shape = ()
        for c in sort!(collect(intersect(operands, plan.cell_broadcasts[nm])))
            c === nm && continue
            ax = haskey(plate_axes, c) ? plate_axes[c] : axes(columns[c])
            isempty(ax) && continue
            shape = try
                Base.Broadcast.broadcast_shape(shape, (first(ax),))
            catch e
                e isa DimensionMismatch || rethrow()
                _fail(c, "column shape $(map(length, ax)) has a different number " *
                    "of indices from the other values the absent observation " *
                    "$nm reads per index: " * sprint(showerror, e))
            end
        end
        cells = _ranked_absent_cells(plan, nm, _absent_cell_shapes(plan, columns, nm),
            isempty(shape) ? 1 : length(only(shape)), () -> _computed_cell_rank(axis_plan, nm))
        cells === nothing && continue
        columns[nm] = _absent_cells(nm, Array{eltype(columns[nm]),_absent_cell_rank(cells)}, cells)
    end
    return columns
end

# The rows bound data give an absent response's law arguments: `name =>
# (rows,)` for each argument `_row_operands` names whose value has known
# integer axes, the first being its observation rows. A predictor gives the
# value of each composed or one-column term (`X * b` for an inline location).
# Arguments the binding leaves absent, scalars and values of unknown shape
# give nothing. An array-per-index cell response takes its cells from
# `_absent_cell_shapes` instead.
function _absent_law_rows(plan::StructuralPlan, r::LikelihoodSpec)
    out = Pair{Symbol,Tuple{Base.OneTo{Int}}}[]
    _cell_broadcast_response(plan, r) && return out
    for name in sort!(collect(_row_operands(r, () -> r.predictor)))
        get(plan.columns, name, nothing) isa _Absent && continue
        i = findfirst(p -> p.name === name, plan.predictors)
        values = i === nothing ? Any[name] : Any[
            t.kind === ComposedTerm ? _composed_expr(plan, plan.predictors[i], t) :
                only(t.columns)
            for t in plan.predictors[i].terms
            if t.kind === ComposedTerm || t.kind === OffsetTerm && length(t.columns) == 1]
        for v in values
            a = _known_axes(plan, v)
            a === nothing || push!(out, name => (Base.OneTo(first(a)::Int),))
        end
    end
    return out
end

# The linear views a plate cell's lowering binds to bound data it reads at
# its index: `local => data` for each `local = Base.vec(data)`.
function _linear_data_locals(body)
    out = Dict{Symbol,Symbol}()
    stmts = Meta.isexpr(body, :block) ? body.args : Any[body]
    for st in stmts
        Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol || continue
        rhs = st.args[2]
        Meta.isexpr(rhs, :call, 2) && rhs.args[2] isa Symbol || continue
        f = rhs.args[1]
        f == GlobalRef(Base, :vec) || f == :(Base.vec) || continue
        out[st.args[1]] = rhs.args[2]
    end
    return out
end

# The domain of the plate column `ex` that iterates an absent response's
# indices: one index per entry of the values its cell gathers at its own
# index (`loc[i]`: another plate's column, a scan state, a bound array,
# whether or not other statements read that array whole) or zips with it,
# among those with a known extent; `nothing` when none has one (`sigma`
# read whole in every cell). Disagreeing extents are refused, as they are
# for the operands of a family's or a caller-owned law's absent response.
function _plate_domain_over_absent(ex::Expr, plate_axes::AbstractDict,
        columns::AbstractDict)
    lam = ex.args[2]
    params = lam.args[1]
    index = first(Meta.isexpr(params, :tuple) ? params.args : Any[params])
    reads = _cell_index_reads(lam.args[2], index)
    union!(reads, Iterators.filter(a -> a isa Symbol, ex.args[1].args[3:end]))
    linear = _linear_data_locals(lam.args[2])
    shape = nothing
    for c in sort!(collect(reads))
        # Bound data a cell reads at its index is read through its linear
        # view (`_ppl_linear_z[i]`, `_ppl_linear_z = vec(z)`).
        source = get(linear, c, c)
        v = get(columns, source, nothing)
        ax = haskey(plate_axes, c) ? plate_axes[c] :
            !(v isa AbstractArray) || v isa _Absent ? continue :
            source === c ? axes(v) : (Base.OneTo(length(v)),)
        isempty(ax) && continue
        shape = shape === nothing ? (first(ax),) : try
            Base.Broadcast.broadcast_shape(shape, (first(ax),))
        catch e
            e isa DimensionMismatch || rethrow()
            _fail(c, "has $(length(first(ax))) indices, and the other values " *
                "a plate over $(_selected_plate_indices(ex)) reads per index " *
                "have $(length(only(shape))): " * sprint(showerror, e))
        end
    end
    return shape
end

# The cells of the absent dotted-cell observation `name`. The program needs
# their rank: the binding's declaration, else the rank the binding being
# rebound observed, else `computed()`, the rank its per-index law arguments
# are proven to have. Per-index data shape each cell (`cells`); without
# them, each of the `n` cells has one entry per axis, and the law supplies
# its actual axes at the current parameter draw. `cells` unchanged when no
# rank is known.
function _ranked_absent_cells(plan::StructuralPlan, name::Symbol, cells, n::Int, computed)
    declared = get(plan.data_values.response_cell_ranks, name, nothing)
    rank = declared
    rank === nothing && (rank = _rebound_cell_ndims(plan, name))
    rank === nothing && (rank = computed())
    rank === nothing && return cells
    cells === nothing && return fill(ntuple(_ -> 1, rank), n)
    k = _absent_cell_rank(cells)
    declared !== nothing && k > declared && _fail(name,
        "rank-$k operands exceed the declared cell rank $declared")
    rank > k || return cells
    return NTuple{rank,Int}[ntuple(j -> j <= k ? s[j] : 1, rank) for s in cells]
end

_absent_cell_rank(cells) = isempty(cells) ? fieldcount(eltype(cells)) : length(first(cells))

# The rank of the arrays a dotted cell's response held per index in the
# binding being rebound, or `nothing` when it held none there.
function _rebound_cell_ndims(plan::StructuralPlan, response::Symbol)
    haskey(plan.cell_broadcasts, response) || return nothing
    old = get(plan.columns, response, nothing)
    old isa _AbsentCells && return ndims(eltype(old))
    _holds_arrays(old) || return nothing
    return eltype(old) <: AbstractArray ? ndims(eltype(old)) : ndims(first(old))
end

_binding_cell_ranks(plan::StructuralPlan) =
    plan.data_values === nothing ? NamedTuple() : plan.data_values.response_cell_ranks

function _response_cell_ranks(plan, declarations)
    declarations isa Union{NamedTuple,AbstractDict} ||
        _fail(:bind, "response_cell_ranks needs a named tuple or symbol-keyed dictionary")
    ranks = Dict{Symbol,Int}()
    for (name, rank) in pairs(declarations)
        # A family's dotted cell (`y[i] .~ Normal.(…)`) is a response; a
        # caller-owned law's (`y[i] .~ LogDensity.(f, …)`) an external
        # observation. Either observes one array per index.
        name isa Symbol && haskey(plan.cell_broadcasts, name) &&
            (any(r -> r.response === name, plan.responses) ||
             any(p -> name in _external_observation_names(p), plan.external_observations)) ||
            _fail(:bind, "response_cell_ranks key $name must name a dotted plate likelihood")
        rank isa Integer && !(rank isa Bool) && 1 <= rank <= typemax(Int) ||
            _fail(name, "an array-valued response cell needs a positive integer rank")
        ranks[name] = rank
    end
    return ranks
end

function _check_response_cell_ranks(ranks, columns)
    for (name, rank) in ranks
        col = columns[name]
        col isa _Absent && continue
        col isa AbstractVector && (isempty(col) ?
            _array_type_rank(eltype(col)) === rank :
            all(c -> c isa AbstractArray && ndims(c) == rank, col)) ||
            _fail(name, "the observed response must hold one rank-$rank array per index")
    end
end

# A dotted `@plate` cell (`y[i] .~ D.(…)`) whose per-index data hold one
# array per index (`x[i]`) observes one array per index: index `i`'s cell has
# the broadcast shape of those data's `i`th arrays. The per-index data are
# the cell's per-index reads and the data read by the values computed over
# the response's own indices (its location plates). `nothing` when none
# holds arrays: each index then observes one value, unless the built graph
# says otherwise (`_absent_typed_as`).
function _absent_cell_shapes(plan::StructuralPlan, columns, response::Symbol)
    haskey(plan.cell_broadcasts, response) || return nothing
    reads = _structural(plan, (:absent_cell_reads, response); columns = :none,
            fresh = false) do
        # Its own name: assigning the enclosing `reads` here would box it.
        acc = Set{Symbol}(plan.cell_broadcasts[response])
        for d in _definitions(plan)
            rd = _definition_reads(d.expr)
            response in rd && union!(acc, rd)
        end
        acc
    end
    operands = sort!([c for c in reads if c !== response &&
        _supplied(get(columns, c, nothing)) && _holds_arrays(get(columns, c, nothing))])
    isempty(operands) && return nothing
    n = length(columns[first(operands)::Symbol])
    all(c -> length(columns[c::Symbol]) == n, operands) || _fail(response, "the arrays " *
        "per index of $(join(operands, ", ")) have different counts, so the " *
        "absent response $response has no one number of cells")
    # With no cells, their array types still determine the broadcast rank.
    # Preserve it in the shape type rather than reading a nonexistent cell.
    if n == 0
        N = maximum(c -> ndims(eltype(columns[c::Symbol])), operands)
        return NTuple{N,Int}[]
    end
    return [map(length, foldl((s, c) -> Base.Broadcast.broadcast_shape(s,
        axes(columns[c::Symbol][i])), operands; init = ())) for i in 1:n]
end

# Missing is a host-side representation. RK receives an owned concrete array
# and a Bool mask, retaining every axis. The neutral stored value is never an
# observation: the generated plate guards density evaluation with the mask.
function _prepare_missing_responses!(plan::StructuralPlan, columns::AbstractDict)
    # A caller-owned law's observation may also be an array of arrays, whose
    # element type does not admit `missing` itself.
    for p in plan.external_observations
        _prepare_missing_external_observation!(plan, columns, p)
    end
    # Only a value that may hold `missing` changes here.
    any(v -> v isa AbstractArray && Missing <: eltype(v), values(columns)) || return columns
    names = Dict(r.response => r for r in plan.responses if r.mi_jobs === nothing)
    for s in _observed_selections(plan, columns)
        names[s.array] = only(r for r in plan.responses if r.label === s.label)
    end
    for (name, r) in names
        value = get(columns, name, nothing)
        value isa AbstractArray || continue
        Missing <: eltype(value) || continue
        present = .!ismissing.(value)
        if !all(present)
            isempty(r.count_columns) && isempty(r.extra_responses) &&
                r.family !== MvNormalCholeskyFam || _fail(r.label,
                "missing components of a joint response require marginalization, which is not built yet")
            _read_only_by_selection(plan, name) || _fail(r.label,
                "missing response $name is also read as a model value; automatic " *
                "likelihood skipping does not define that value")
        end
        _own_present_entries!(columns, name, value, present,
            _valueless_response_eltype(r), r.label, "response")
    end
    return columns
end

# The owned numeric storage and presence mask of an observed array whose type
# admits `missing`: `valueless` is the element type of an array that carries
# none (all entries `Missing`).
function _own_present_entries!(columns::AbstractDict, name::Symbol, value::AbstractArray,
        present::AbstractArray{Bool}, valueless::Type, label, what::String)
    T = Base.nonmissingtype(eltype(value))
    # An all-Missing array carries no numeric type.
    T === Union{} && (T = valueless)
    T <: Real && isconcretetype(T) || _fail(label,
        "$what $name needs a concrete numeric type beside Missing, got $(eltype(value))")
    owned = Array{T}(undef, size(value))
    map!(x -> ismissing(x) ? one(T) : convert(T, x), owned, value)
    columns[name] = owned
    # An observation whose type admits `missing` has its presence mask however
    # many entries are missing, none included: the program reads the mask,
    # so one program serves every absence pattern of that type.
    maskname = _observed_mask_name(name)
    haskey(columns, maskname) && _fail(label, "data name $maskname is reserved for observation presence")
    columns[maskname] = Array(present)
    return columns
end

# A caller-owned law observed with `.~` scores every entry of its array as
# one event: `y .~ Categorical(p)` over given probabilities (the
# `LogDensity` route of `_vector_observation_rhs`), `y .~ Categorical.(ps)`,
# a plate's `y[i] ~ Categorical(p)`, or `y .~ LogDensity.(f, …)`. Its
# missing entries are skipped as a response's are: owned storage beside a
# presence mask, which its density plate reads (`_external_density_statements`).
# Its observation is the array itself or a selection of it (`y[2:4]`,
# `y[eachindex(y)]`), whose entries are entries of that array.
function _external_observation_maskable(plan::StructuralPlan, p)
    p.args.broadcast || return false
    _cell_broadcast_observation(plan, p.name) && return false
    observation = get(p.args, :observation, p.name)
    return observation === p.name ||
        Meta.isexpr(observation, :ref) && observation.args[1] === p.name
end

# The element type of an external observation's array that carries no value:
# a categorical law observes integer labels and a multinomial law integer
# counts; another caller-owned law receives Float64 values, as an absent
# observation does.
_valueless_external_eltype(p) =
    _mentions(p.args.rhs, GlobalRef(@__MODULE__, :_ppl_categorical_logdensity)) ||
        _mentions(p.args.rhs, _MULTINOMIAL_LOGDENSITY) ? Int : Float64
_mentions(ex, target) = ex == target || ex isa Expr && any(a -> _mentions(a, target), ex.args)

function _prepare_missing_external_observation!(plan::StructuralPlan, columns::AbstractDict, p)
    maskable = _external_observation_maskable(plan, p)
    for name in _external_observation_names(p)
        value = get(columns, name, nothing)
        value isa AbstractArray || continue
        if !(Missing <: eltype(value))
            # An array of arrays (`words[m] .~ Categorical(q)` in a plate):
            # presence covers the entries of the observed array, so an inner
            # array's missing entry would reach the law.
            _holds_missing(value) && _fail(p.label, "observation $name holds arrays " *
                "with missing entries, which this observation cannot skip; bind only " *
                "present entries")
            continue
        end
        present = .!ismissing.(value)
        if !maskable
            # The law's events are not the array's entries here, so neither
            # skipping a missing entry (which changes its event) nor dropping
            # its event (which drops the event's present entries) observes
            # what the statement says. Binding refuses instead of evaluating
            # the law at `missing`.
            all(present) && continue
            _fail(p.label, "observation $name holds missing entries, but " *
                _external_event_span(plan, p) * ", so a missing entry cannot be " *
                "skipped on its own; observe the entries one by one with `.~` under " *
                "a law of one entry, or bind only complete events")
        end
        all(present) || _read_only_by_selection(plan, name) || _fail(p.label,
            "missing observation $name is also read as a model value; automatic " *
            "likelihood skipping does not define that value")
        _own_present_entries!(columns, name, value, present,
            _valueless_external_eltype(p), p.label, "observation")
    end
    return columns
end

_external_event_span(plan, p) =
    !p.args.broadcast ? "its undotted `~` scores the whole array as one event" :
    _cell_broadcast_observation(plan, p.name) ?
        "it is observed one array per index, each array one event" :
        "its statement observes `$(get(p.args, :observation, p.name))`, " *
        "whose events each span several entries"

# Selected observation arguments have private gensym producers, one per
# argument in _desugar_selected_plate. Their cell locals belong to that
# observation, and so does a data-only local with a column of its own that
# only they read (`_emit_cell_values!`). Guard those producers at binding and
# generation; public value definitions and latent prior arguments retain their
# ordinary evaluation.
function _guard_missing_observation_argument(name, ex, plan, columns)
    indices = _selected_plate_indices(ex)
    indices === nothing && return ex
    private(n) = Base.isgensym(n) && occursin("_rkppl_selected", String(n))
    shared = _is_shared_observed_local(name)
    # Location extraction can retain the private argument as an OffsetTerm
    # reading a synthetic column, instead of keeping its plate in the term.
    shared || private(name) || any(p -> private(p.name) &&
        any(t -> name in t.columns, p.terms), plan.predictors) || return ex
    # A cell local that only observation arguments read is skipped where all
    # of their observations are: an argument's plate reads the local whole,
    # so the observations are those of the arguments it feeds.
    targets = Set{Symbol}([name])
    if shared || _is_observed_cell_local(name)
        targets = _observed_local_arguments(plan, name, columns)
        (targets === nothing || isempty(targets)) && return ex
    end
    readers = [r for r in plan.responses if
        !isdisjoint(targets, _response_reads(plan, r, targets))]
    isempty(readers) && return ex
    present = nothing
    for r in readers
        r.range isa Expr || return ex
        rows = _response_range_indices(columns, r)
        # Resolved module calls spell Base.eachindex, while the response
        # range retains eachindex. Compare their ordinary bound indices.
        collect(_eval_value_expr(indices, n -> columns[n], r.label)) == rows || return ex
        value = get(columns, r.response, nothing)
        value isa AbstractArray || return ex
        maskname = _observed_mask_name(r.response)
        # A bound response's presence is its mask column, which the program
        # reads (a data value, never a constant spliced into the program). A
        # definition evaluated while binding, before the mask exists, reads
        # the presence of the raw value.
        selected = if haskey(columns, maskname)
            Expr(:ref, maskname, indices, r.range.args[3:end]...)
        else
            Missing <: eltype(value) || return ex
            QuoteNode(Array((.!ismissing.(value))[rows, r.range.args[3:end]...]))
        end
        present = present === nothing ? selected :
            Expr(:call, GlobalRef(Base, :broadcast), GlobalRef(Base, :|), present, selected)
    end
    shared && return _present_rows_plate(ex, indices, present)
    # The skipped arm's value is never read: the density is guarded by the
    # same presence. A live argument is computed from the Float64 packed
    # parameters, so its skipped arm is a Float64 zero and the cell stays
    # concretely typed. A bound argument is evaluated at preparation, where
    # `_concrete_guarded_numeric_storage` promotes its storage, so an Int `0`
    # keeps an integer argument integer.
    skipped = _guarded_argument_is_bound(ex, columns) ? 0 : 0.0
    guarded = deepcopy(ex)
    inputs, lambda = guarded.args
    # Named by its position among the cell's formals: it is local to this cell,
    # and a binding of one program spells one type (snag `gensym-in-kernel-54164b85`).
    lane = Symbol("##_rkppl_argument_present#", length(lambda.args[1].args))
    push!(inputs.args, present)
    push!(lambda.args[1].args, lane)
    lambda.args[2] = Expr(:block, LineNumberNode(0, :rkppl_plate),
        Expr(:if, lane, lambda.args[2], skipped))
    return guarded
end

# A cell local that only observation arguments read, directly or through
# other such locals, carries their marker (`_emit_cell_values!`).
_is_observed_cell_local(name::Symbol) =
    Base.isgensym(name) && occursin("_rkppl_selected_local", String(name))

# A cell local that reads more than data and that only arguments of several
# observations read keeps one column, which a cell query of those
# observations computes once (`_emit_cell_values!`).
_is_shared_observed_local(name::Symbol) =
    Base.isgensym(name) && occursin("_rkppl_shared_local", String(name))

# A shared observed local's column computes its own row where one of its
# observations is present, and a present row elsewhere. A row where all of
# them are missing then reads none of its own data, and no reader reads its
# value: each argument is guarded by its own observation's presence. The
# substituted positions are data, so they are computed once. Unlike a skipped
# arm, a value computed at another row has the local's type, whatever it is,
# so the column stays concretely typed (CONTRIBUTING "Concrete programs"); and
# it raises only what that present row raises anyway. The other cell columns
# the local reads, by position, are read at the same positions, so a
# substituted row never pairs one row's data with another row's values.
function _present_rows_plate(ex, indices, present)
    substituted = deepcopy(ex)
    inputs = substituted.args[1].args
    positions = Expr(:call, GlobalRef(@__MODULE__, :_present_positions), present)
    at(column) = Expr(:call, GlobalRef(Base, :getindex), column, positions)
    inputs[2] = Expr(:call, GlobalRef(Base, :collect),
        at(Expr(:call, GlobalRef(Base, :collect), indices)))
    for k in 3:length(inputs)
        inputs[k] = at(inputs[k])
    end
    return substituted
end

# Each position where `present` holds, and the first such position where it
# does not. With no present position, every position is its own: no
# observation reads the column then. Straight-line, so `jax_source`
# translates it as it is.
function _present_positions(present)
    own = Base.broadcast(|, present, !any(present))
    return Base.broadcast(ifelse, own, eachindex(present), argmax(present))
end

# The observation arguments an observed cell local feeds, through other such
# locals, or `nothing` when a definition that reads it is not guarded: that
# definition would read the local's skipped arm.
function _observed_local_arguments(plan, name::Symbol, columns)
    exprs, _ = _definition_exprs(plan)
    arguments = Set{Symbol}()
    for (reader, def) in exprs
        (reader === name || !_expr_has_sym(def, name)) && continue
        _guard_missing_observation_argument(reader, def, plan, columns) === def &&
            return nothing
        if _is_observed_cell_local(reader) || _is_shared_observed_local(reader)
            inner = _observed_local_arguments(plan, reader, columns)
            inner === nothing && return nothing
            union!(arguments, inner)
        else
            push!(arguments, reader)
        end
    end
    return arguments
end

# Whether a guarded cell reads only bound values. An observed cell local is
# data-only by construction (`_emit_cell_values!`), so binding computes it too.
function _guarded_argument_is_bound(ex, columns)
    bound(names) = all(s -> haskey(columns, s) || _is_observed_cell_local(s), names)
    return all(inp -> bound(_expr_value_symbols(inp)), ex.args[1].args[2:end]) &&
        bound(_plate_column_captures(ex))
end

# A guarded data-only cell returns its value, or its integer neutral arm at a
# skipped row. Its preparation-time result needs concrete storage before
# becoming an RK bound operand. Numbers promote the neutral arm. Values of
# another type (a vector per row) hold a present row's value at the skipped
# rows instead: no reader reads them, since each is guarded by a presence the
# cell's own includes.
function _concrete_guarded_numeric_storage(value)
    value isa AbstractArray && !isconcretetype(eltype(value)) && !isempty(value) ||
        return value
    if all(v -> v isa Real, value)
        T = foldl((t, v) -> promote_type(t, typeof(v)), value; init=Union{})
        return isconcretetype(T) ? T.(value) : value
    end
    skipped(v) = v isa Int && iszero(v)
    present = Iterators.filter(!skipped, value)
    T = mapreduce(typeof, typejoin, present)
    isconcretetype(T) && !(T <: Real) || return value
    filler = first(present)
    return T[skipped(v) ? filler : v for v in value]
end

_concrete_guarded_argument(ex) = Expr(:call,
    GlobalRef(@__MODULE__, :_concrete_guarded_numeric_storage), ex)

"""Broadcast domains of bound observation statements: `(; rows, total,
domains)`, where `domains` maps response labels to Julia broadcast axes.
Singleton operands do not join independent domains. Structured constructors
retain their existing row-domain validation.
Several domains beside slots outside `_MULTI_AXIS_SLOTS` are not built yet."""
function _observation_axes(plan::StructuralPlan)
    _uses_structured_observation_axes(plan) && return _structured_observation_axes(plan)
    modelvals, managed = _axis_exempt_columns(plan)
    perobs = Set{Symbol}(k for (k, v) in plan.columns
        if k ∉ modelvals && k ∉ managed &&
            v isa AbstractArray)
    resps = [r.response for r in plan.responses]
    all(in(perobs), resps) || return nothing
    isempty(resps) && return nothing
    reads = [_response_reads(plan, r, perobs) for r in plan.responses]
    designs = _observation_design_columns(plan)
    colaxes = Dict{Symbol,Tuple}(c => c in designs ? (axes(plan.columns[c], 1),) :
        axes(plan.columns[c]) for c in perobs)
    domains = Dict{Symbol,Tuple}()
    for (r, rd) in zip(plan.responses, reads)
        responseaxes = r.range isa Expr ? axes(_selected_response_column(plan, r)) :
            (_joint_matrix_outcomes(r) && plan.columns[r.response] isa AbstractMatrix) ?
                (axes(plan.columns[r.response], 1),) : colaxes[r.response]
        # `eachrow(E)` supplies one threshold-effect vector per response
        # cell. Its stage axis belongs to the ordinal law, not the broadcast
        # domain. Keep that role local to this reader of the ordinary matrix.
        axesread(c) = (c === r.threshold_effects ||
                (_joint_matrix_means(r) && c === r.predictor &&
                 plan.columns[c] isa AbstractMatrix)) ?
            (axes(plan.columns[c], 1),) : colaxes[c]
        operandaxes(c) = r.range isa Expr && r.response in plan.indexed_observations ?
            _indexed_operand_axes(plan, r, c, c in designs || c === r.threshold_effects) : axesread(c)
        valuesread = r.range isa Expr ? _response_reads(plan, _with(r; range=nothing), perobs) : rd
        if r.response in plan.indexed_observations
            domain = responseaxes
            n = prod(length, domain; init = 1)
            if n == 0
                # An empty authored loop never indexes its other operands.
                domains[r.label] = domain
                continue
            end
            for c in rd
                c === r.response && continue
                operandaxes(c) == domain && continue
                m = prod(length, operandaxes(c); init = 1)
                m < n && _fail(c, "indexed column length $m ≠ the $n " *
                    "rows of $(r.response); explicit `@plate` indexing " *
                    "does not stretch singleton operands")
                _fail(c, "explicit `@plate` indexing with different " *
                    "operand axes is not built yet: $c has $(colaxes[c]), " *
                    "$(r.response) has $domain")
            end
        end
        domain = responseaxes
        for c in sort!(collect(setdiff(rd, (r.response,))))
            c in valuesread || continue # a range source contributes indices, not broadcast values
            domain = try
                Base.Broadcast.broadcast_shape(domain, operandaxes(c))
            catch e
                e isa DimensionMismatch || rethrow()
                if length(colaxes[c]) == length(domain) == 1
                    _fail(c, "column length $(length(plan.columns[c])) ≠ " *
                        "the $(length(only(domain))) rows of $(r.response), " *
                        "which an observation statement reads beside it " *
                        "(one observation axis): " * sprint(showerror, e))
                end
                _fail(c, "column shape $(size(plan.columns[c])) is not " *
                    "broadcast-compatible with response $(r.response): " *
                    sprint(showerror, e))
            end
        end
        domains[r.label] = domain
    end
    several = length(unique(values(domains))) > 1
    lens = join(sort!(unique(prod(length, a; init = 1) for a in values(domains))), ", ")
    if several
        for f in fieldnames(StructuralPlan)
            f in _MULTI_AXIS_SLOTS && continue
            isempty(getfield(plan, f)) || _fail(:plan, "the responses " *
                "observe $lens rows (several observation axes), and `$f` " *
                "reads or sizes by a single observation axis — `$f` beside " *
                "several observation axes is not built yet")
        end
        for r in plan.responses
            r.mi_jobs === nothing || _fail(r.label, "mi() missingness on " *
                "$(r.response) beside several observation axes is not built yet")
        end
    elseif any(r -> r.mi_jobs !== nothing, plan.responses)
        return nothing
    end
    # Shared singleton operands impose no domain. Shared non-singleton
    # operands join equal domains; partially shared dimensions can also
    # broadcast over distinct response domains.
    link = collect(eachindex(reads))
    root(i) = link[i] == i ? i : (link[i] = root(link[i]))
    owner = Dict{Tuple{Symbol,Tuple},Int}()
    for (i, rd) in enumerate(reads), c in rd
        all(a -> length(a) == 1, colaxes[c]) && continue
        key = (c, domains[plan.responses[i].label])
        link[root(i)] = root(get!(owner, key, i))
    end
    axisrows = Dict{Symbol,Int}()
    total = 0
    for i in eachindex(reads)
        root(i) == i || continue
        members = [j for j in eachindex(reads) if root(j) == i]
        n = prod(length, domains[plan.responses[i].label]; init = 1)
        total += n
        for j in members, c in sort!(collect(reads[j]))
            axisrows[c] = prod(length, colaxes[c]; init = 1)
        end
    end
    for c in sort!(collect(perobs))
        haskey(axisrows, c) && continue
        several && _fail(c, "column $c has $(size(plan.columns[c])) shape, " *
            "but no observation statement reads it, so it has no axis")
    end
    several || (total = prod(length, first(values(domains)); init = 1))
    return (; rows = axisrows, total, domains)
end

# A matrix used in a matrix-vector product contributes its row axis.
# Its columns remain the contracted dimension, rather than observations.
function _observation_design_columns(plan::StructuralPlan)
    out = Set{Symbol}()
    for (B, w) in _named_matrix_products(plan)
        get(plan.columns, B, nothing) isa AbstractMatrix &&
            _observation_array_operand(plan, w) && push!(out, B)
    end
    return out
end

# The products `B * w` of a name `B` in the plan's definitions and composed
# terms, as `(B, w)`. Once per structure.
_named_matrix_products(plan::StructuralPlan) =
    _structural(plan, (:named_matrix_products,); columns = :none, fresh = false) do
        out = Tuple{Symbol,Any}[]
        function visit(ex)
            ex isa Expr || return
            ex.head === :call && length(ex.args) == 3 && ex.args[1] === :* &&
                ex.args[2] isa Symbol && push!(out, (ex.args[2], ex.args[3]))
            foreach(visit, ex.args)
        end
        for d in _definitions(plan)
            visit(d.expr)
        end
        for p in plan.predictors, t in p.terms
            t.kind === ComposedTerm && visit(t.options.tree)
        end
        out
    end

# An opaque helper can obscure sizes without making a broadcast with a
# known array scalar-valued. Follow definitions and elementwise operands;
# an undotted opaque call alone proves no array shape.
function _observation_array_operand(plan, ex, seen = Set{Symbol}())
    a = _value_axes(plan, ex; data_axes = true)
    a === nothing || return !isempty(a)
    if ex isa Symbol
        ex in seen && return false
        push!(seen, ex)
        d = _find_definition(plan, ex)
        result = d !== nothing && _observation_array_operand(plan, d.expr, seen)
        delete!(seen, ex)
        return result
    end
    ex isa Expr || return false
    if _is_dotted_call(ex)
        return any(x -> _observation_array_operand(plan, x, seen), ex.args[2].args)
    elseif ex.head === :call && _symbol_in(ex.args[1], ELEMENTWISE_OPS)
        return any(x -> _observation_array_operand(plan, x, seen), ex.args[2:end])
    end
    return false
end

"""Observation count of a response's full domain. Ordinary elementwise
responses use broadcast cells; structured responses retain their row contract."""
function _response_rows(plan::StructuralPlan, r::LikelihoodSpec)::Int
    if !_uses_structured_observation_axes(plan) && haskey(plan.columns, r.response)
        obs = _observation_axes(plan)
        obs === nothing || return prod(length, obs.domains[r.label]; init = 1)
    end
    return _structured_response_rows(plan, r)
end

"""Rows of a response's full observation axis; mi() packs only its observed
entries, so its location's data establishes the full axis."""
function _structured_response_rows(plan::StructuralPlan, r::LikelihoodSpec)
    r.range isa Expr && return length(_selected_response_column(plan, r))
    r.mi_jobs === nothing && haskey(plan.columns, r.response) &&
        return _column_nrows(plan.columns[r.response])
    reads = _response_reads(plan, r, _row_columns(plan))
    ns = unique!(Int[_column_nrows(plan.columns[c]) for c in reads]::Vector{Int})
    length(ns) == 1 && return only(ns)
    isempty(ns) && return plan.n_obs
    _fail(r.label, "mi() location reads columns with different rows $ns")
end

"""Bound vector and matrix columns that carry observation rows: every
column except model-level values and mi()-managed columns."""
function _row_columns(plan::StructuralPlan)
    modelvals, _ = _axis_exempt_columns(plan)
    managed = _mi_managed_columns(plan)
    return Set{Symbol}(k for (k, v) in plan.columns
        if k ∉ modelvals && k ∉ managed && v isa Union{AbstractVector,AbstractMatrix})
end

"""Rows of an observation-shaped value, resolved from its bound inputs.
Values with no data anchor (an intercept or dar path) use their response
consumers. No dimension is inferred from the total of unrelated axes."""
function _value_rows(plan::StructuralPlan, name::Symbol)
    ns = _value_row_counts(plan, name)
    length(ns) == 1 && return only(ns)
    if isempty(ns)
        axes = unique!(Int[_response_rows(plan, r) for r in plan.responses]::Vector{Int})
        length(axes) == 1 && return only(axes)
        isempty(axes) && return plan.n_obs
        _fail(name, "value $name has no data range or response to establish its rows")
    end
    _fail(name, "value $name reads or feeds different row counts $ns")
end

# The distinct row counts that establish `name`'s rows (see `_value_rows`):
# its own data column, the row columns it reads, else the responses it
# feeds. Empty when none applies; several when they disagree.
function _value_row_counts(plan::StructuralPlan, name::Symbol)
    haskey(plan.columns, name) && return [_column_nrows(plan.columns[name])]
    reads = _response_reads(plan, name, _row_columns(plan))
    ns = unique!(Int[_column_nrows(plan.columns[c]) for c in reads]::Vector{Int})
    isempty(ns) || return ns
    names = Set{Symbol}([name])
    return unique!(Int[_response_rows(plan, r) for r in plan.responses
        if name in _response_reads(plan, r, names)]::Vector{Int})
end

function _plate_rows(plan::StructuralPlan, p::PlateParameter;
        active = Set{Symbol}())
    p.range isa UnitRange && return length(p.range)
    _plate_count_range(p.range) && return _plate_count_rows(plan, p)
    if p.range isa Expr
        return _value_iterator_length(plan, p.label, p.range, active)
    end
    p.range isa Symbol && return _value_iterator_length(plan, p.label,
        Expr(:call, :eachindex, p.range), active)
    return _value_rows(plan, p.name)
end

# The cells of a latent plate over `1:N`, with `N` read from bound data: the
# authored range evaluated as Julia, so an endpoint below 1 is an empty loop.
# Only data can size the latent, and its cells are integer positions.
function _plate_count_rows(plan::StructuralPlan, p::PlateParameter)
    what = "latent plate range `$(p.range)`"
    cells = _bound_data_value(plan, p.range, p.label, what)
    cells isa AbstractUnitRange{<:Integer} ||
        _fail(p.label, "$what must be a range of integer positions, got $(repr(cells))")
    return length(cells)
end

# The length of `eachindex(v)` / `axes(v, d)` from bound data and declared
# axes, without evaluating sampled values. A latent plate requires it; a
# retained cell plate reads its live iterator when it is unavailable
# (`required = false` returns `nothing`).
function _value_iterator_length(plan::StructuralPlan, label,
        iterator, active = Set{Symbol}(); required::Bool = true)
    source = iterator.args[2]
    # The walk marks the names it is inside in a set of its own: `active`
    # may be one a recorded data fact holds across bindings.
    shape = _value_axes(plan, source, copy(active); data_axes = true)
    # A response cannot determine an unrelated value's extent. Resolve
    # data and declared axes without running sampled values; an opaque
    # live result whose shape is unavailable remains a capability gap.
    shape === nothing && !required && return nothing
    shape === nothing && _fail(label, "latent plate iterator " *
        "$(repr(iterator)) has no extent established by bound data; " *
        "the shape of $source cannot be inferred without evaluating " *
        "sampled values")
    # Julia numbers and zero-dimensional arrays have one index too.
    sizes = Int[d isa Integer ? d : _array_dim_size(plan, source, label, d)
        for d in shape]
    iterator.args[1] === :eachindex && return prod(sizes)
    k = iterator.args[3]
    return k <= length(sizes) ? sizes[k] : 1
end

# Whether a definition's cell read `_ppl_axis_codes(g, X, j, n)` looks `g`'s
# labels up on a level axis the plan infers for X (otherwise it reads positions).
function _axis_codes_label_read(plan::StructuralPlan, x::Expr)
    name, axis, n = x.args[3]::Symbol, x.args[4]::Int, x.args[5]::Int
    axes = _gather_axes(plan, name)
    return axes !== nothing && length(axes) == n && _is_levels_dim(axes[axis])
end

# Missing is a valid label, but remains invalid numeric evidence. Only
# exempt a column when every read is a declared level axis or its gather.
# A second, numeric read of that same column removes the exemption. Once per
# structure: it reads the column names, never a column value.
_label_only_columns(plan::StructuralPlan) = _structural_set(
    () -> _uncached_label_only_columns(plan), plan, (:label_only_columns,))

function _uncached_label_only_columns(plan::StructuralPlan)
    labels, numeric = Set{Symbol}(), Set{Symbol}()
    raw = Set{Symbol}(keys(plan.columns))
    function visit(x)
        if x isa Symbol
            x in raw && push!(numeric, x)
        elseif x isa ArrayParameter
            for f in fieldnames(ArrayParameter)
                if f === :dims
                    for d in x.dims
                        g = _level_pool_source(d)
                        g === nothing ? visit(d) : push!(labels, g)
                    end
                else
                    visit(getfield(x, f))
                end
            end
        elseif x isa LevelMap
            push!(labels, x.column)
        elseif x isa TermSpec && x.kind === FactorTerm
            union!(labels, x.columns)
            visit(x.options)
        elseif x isa Expr
            if x.head === :call && !isempty(x.args)
                fn = x.args[1]
                if length(x.args) == 2 && x.args[2] isa Symbol &&
                        (_symbol_in(fn, (:levels, :unique, :_ppl_axis_values)) ||
                         fn isa GlobalRef && isdefined(fn.mod, fn.name) &&
                            getfield(fn.mod, fn.name) in (Base.unique, DataAPI.levels))
                    push!(labels, x.args[2])
                    return nothing
                elseif fn === :_ppl_axis_codes && length(x.args) == 5 &&
                        !_axis_codes_label_read(plan, x)
                    # A definition read by positions (`_plate_column_gather_rewrite`).
                    visit(x.args[2])
                    return nothing
                elseif _symbol_in(fn, (:_ppl_codes, :_ppl_axis_codes))
                    push!(labels, x.args[2])
                    fn === :_ppl_codes && push!(labels, x.args[3])
                    return nothing
                end
            elseif _is_gather_ref(plan, x)
                d = _gather_axis(plan, x)
                if _is_levels_dim(d)
                    axis = _gather_index_axis(plan, x)
                    push!(labels, x.args[axis + 1])
                    for (i, a) in enumerate(x.args)
                        i == axis + 1 || visit(a)
                    end
                    return nothing
                end
            end
            foreach(visit, x.args)
        elseif x isa Union{AbstractArray,Tuple,NamedTuple,AbstractSet}
            for v in x
                visit(v)
            end
        elseif isstructtype(typeof(x)) && parentmodule(typeof(x)) === @__MODULE__
            for f in fieldnames(typeof(x))
                isdefined(x, f) && visit(getfield(x, f))
            end
        end
        return nothing
    end
    for f in fieldnames(StructuralPlan)
        f in (:columns, :roles, :n_obs, :submodel_scopes, :cell_broadcasts,
            :frozen, :data_values, :draw_source, :documentation,
            :number_arguments, :observation_names) && continue
        visit(getfield(plan, f))
    end
    return setdiff!(labels, numeric)
end

function _validate_columns(plan::StructuralPlan)
    plan.n_obs >= 0 || _fail(:plan, "n_obs must be nonnegative, got $(plan.n_obs)")
    modelvals, managed = _axis_exempt_columns(plan)
    labelcols = _label_only_columns(plan)
    axes = _observation_axes(plan)
    axes === nothing || !hasproperty(axes, :domains) || axes.total == plan.n_obs || _fail(:plan,
        "n_obs $(plan.n_obs) disagrees with the $(axes.total) broadcast observations")
    for (name, col) in plan.columns
        name in modelvals && continue
        _uses_structured_observation_axes(plan) && col isa AbstractArray &&
            ndims(col) > 2 && _fail(name, "structured per-observation data " *
                "$name must retain its vector or matrix row contract")
        # Kernel-managed columns (slices + scalar expansions) carry two
        # lengths by design — they validate under kernel rules, not here.
        # On several observation axes a column has its axis's rows.
        n = axes === nothing ? plan.n_obs : get(axes.rows, name, plan.n_obs)
        if axes !== nothing && hasproperty(axes, :domains) && haskey(axes.rows, name)
            # The response's broadcast_shape check validated every axis.
        elseif col isa AbstractMatrix
            size(col, 1) == n ||
                _fail(name, "matrix column has $(size(col, 1)) rows ≠ " *
                      "n_obs $n")
            size(col, 2) >= 1 ||
                _fail(name, "design matrix has 0 columns " *
                      "(bind ≥ 1 predictor column)")
            eltype(col) <: Real ||
                _fail(name, "matrix column must be numeric, " *
                      "got $(eltype(col))")
        else
            name in managed || length(col) == n || length(col) == 1 ||
                _fail(name, "column length $(length(col)) ≠ n_obs $n")
        end
        name in labelcols || !_supplied(col) || !any(ismissing, col) ||
            _fail(name, "column contains missing (slice 1 has no missingness machinery)")
    end
    return nothing
end

function _expr_names!(out::Set{Symbol}, ex)
    ex isa Symbol && (push!(out, ex); return nothing)
    ex isa Expr || return nothing
    for a in ex.args
        _expr_names!(out, a)
    end
    return nothing
end

function _expr_names(ex)::Set{Symbol}
    out = Set{Symbol}()
    _expr_names!(out, ex)
    return out
end

function _validate_name_tables(plan::StructuralPlan)
    pnames = [p.name for p in plan.predictors]
    length(unique(pnames)) == length(pnames) ||
        _fail(:plan, "duplicate predictor names")
    params = [p.name for p in plan.parameters]
    assigns = [a.name for a in plan.assignments]
    deriveds = [d.name for d in plan.derived]
    plates = [p.name for p in plan.plate_parameters]
    scanstates = Symbol[st for s in plan.scans for st in s.states]
    vectors = [p.name for p in plan.vector_parameters]
    mats = Symbol[m.name for m in plan.matrices]
    length(unique(params)) == length(params) || _fail(:plan, "duplicate parameter names")
    length(unique(assigns)) == length(assigns) ||
        _fail(:plan, "duplicate assignment names")
    length(unique(deriveds)) == length(deriveds) ||
        _fail(:plan, "duplicate derived-column names")
    length(unique(plates)) == length(plates) ||
        _fail(:plan, "duplicate plate-parameter names")
    length(unique(scanstates)) == length(scanstates) ||
        _fail(:plan, "duplicate scan-state names")
    length(unique(vectors)) == length(vectors) ||
        _fail(:plan, "duplicate vector-parameter names")
    length(unique(mats)) == length(mats) ||
        _fail(:plan, "duplicate design-matrix names")
    for (l, r, what) in ((params, assigns, "parameters and assignments"),
        (params, deriveds, "parameters and derived columns"),
        (assigns, deriveds, "assignments and derived columns"),
        (plates, params, "plate parameters and parameters"),
        (plates, assigns, "plate parameters and assignments"),
        (plates, deriveds, "plate parameters and derived columns"),
        (params, scanstates, "parameters and scan states"),
        (assigns, scanstates, "assignments and scan states"),
        (deriveds, scanstates, "derived columns and scan states"),
        (plates, scanstates, "plate parameters and scan states"),
        (vectors, params, "vector parameters and parameters"),
        (vectors, assigns, "vector parameters and assignments"),
        (vectors, deriveds, "vector parameters and derived columns"),
        (vectors, plates, "vector parameters and plate parameters"),
        (vectors, scanstates, "vector parameters and scan states"),
        (mats, params, "design-matrix names and parameters"),
        (mats, assigns, "design-matrix names and assignments"),
        (mats, deriveds, "design-matrix names and derived columns"),
        (mats, plates, "design-matrix names and plate parameters"),
        (mats, scanstates, "design-matrix names and scan states"),
        (mats, vectors, "design-matrix names and vector parameters"))
        overlap = intersect(l, r)
        isempty(overlap) ||
            _fail(:plan, "names in both $what: $(join(overlap, ", "))")
    end
    allnames = union(params, assigns, deriveds, plates, scanstates,
        vectors, mats)
    arrays = _array_names(plan)
    length(unique(arrays)) == length(arrays) ||
        _fail(:plan, "duplicate array-parameter names")
    overlap = intersect(arrays, allnames)
    isempty(overlap) || _fail(:plan, "names in both array parameters and " *
        "other parameters/assignments/derived/plate/scan/vector/" *
        "matrix names: $(join(overlap, ", "))")
    allnames = union(allnames, arrays)
    for pn in pnames
        pn in allnames && _fail(
            :plan,
            "predictor $pn collides with a parameter/assignment/derived/plate/scan/vector/matrix name",
        )
        block_name(pn) in allnames && _fail(
            :plan,
            "parameter/assignment/derived/plate/scan/vector/matrix $(block_name(pn)) collides with predictor $pn block name",
        )
    end
    for n in Iterators.flatten((pnames, params, assigns, deriveds, plates, scanstates, vectors, mats))
        _check_name_hygiene(n)
    end
    return nothing
end

# A scan is non-centered when a step writes a carried array
# deterministically (`state[loopvar] = ...`): the layout slice then holds the
# sampled seeds and the per-step innovations, and the emitter reconstructs
# every carried array via the RK-core `scan(...)` carry-fold. Otherwise
# (every carried write samples) the slice holds the state itself (centered
# form). Mixed statements and tuple carries use the ordered reconstruction.
_is_noncentered_scan(s::ScanSpec) =
    !(length(s.states) == 1 && all(f -> f.kind === :sample, s.setup) &&
        length(s.step) == 1 && only(s.step).kind === :sample && only(s.step).indexed)

# A scan's trajectory length: a literal, a supplied integer value, or the
# consuming response's rows for the historical unsupplied length-name form.
_scan_length(plan::StructuralPlan, s::ScanSpec) =
    s.hi isa Int ? s.hi : haskey(plan.columns, s.hi) ?
        _scan_bound_length(plan.columns[s.hi], s) : _value_rows(plan, first(s.states))

function _scan_bound_length(value, s)
    (value isa Integer && !(value isa Bool) && value >= s.lo - 1) ||
        _fail(s.label, "scan bound $(s.hi) must bind an integer at least $(s.lo - 1), got $(repr(value))")
    return Int(value)
end

# A non-centered scan's latent slice length: one coordinate per sampled seed,
# plus `T - m` per innovation local (one per loop iteration).
_scan_latent_size(s::ScanSpec, T::Int) =
    count(f -> f.kind === :sample, s.setup) +
    count(st -> st.kind === :sample, s.step) * (T - (s.lo - 1))

# In-graph name of a non-centered scan's latent slice
# (`_ppl_scan_z_<first state>`). Reserved-prefix validation guarantees no
# user name collides with it; the state names themselves bind the
# reconstruction.
_scan_innovation_name(s::ScanSpec) = Symbol(:_ppl_scan_z_, first(s.states))

# Structural invariants of each sequential recurrence. The surface parser
# (`parse_scan_block`) already enforces these; this is defense-in-depth for a
# hand-built plan and the invariants the layout/emitter will rely on.
function _validate_scans(plan::StructuralPlan)
    for s in plan.scans
        isempty(s.states) && _fail(s.label, "a scan carries no array")
        length(unique(s.states)) == length(s.states) || _fail(s.label,
            "scan carried arrays $(s.states) repeat a name")
        m = s.lo - 1
        m >= 1 || _fail(s.label,
            "scan loop start $(s.lo) leaves no seed fill (start at 2 or later)")
        for a in s.states
            idx = [f.index for f in s.setup if f.target === a]
            idx == collect(1:m) || _fail(s.label,
                "scan carried array $a must be seeded at 1..$m in order " *
                "(the loop starts at $(s.lo)), got seed indices $idx")
        end
        for f in s.setup
            f.target in s.states || _fail(s.label,
                "scan seed fill targets $(f.target), which is not a carried " *
                "array of the scan $(s.states)")
            f.kind in (:sample, :assign) || _fail(s.label,
                "scan seed fill kind must be :sample or :assign, got " *
                "$(repr(f.kind))")
        end
        s.maxlag >= 0 || _fail(s.label, "scan maxlag must be nonnegative")
        isbound(plan) && _resolve_scan(plan, s)
        m >= s.maxlag || _fail(s.label,
            "scan maxlag $(s.maxlag) exceeds the $m seeded value(s) per array")
        for a in s.states
            n = count(st -> st.indexed && st.target === a, s.step)
            n == 1 || _fail(s.label,
                "scan recurrence must write its carried array $a exactly " *
                "once per step, got $n write(s)")
        end
        for st in s.step
            st.indexed && !(st.target in s.states) && _fail(s.label,
                "scan step writes $(st.target)[$(s.loopvar)], which is not a " *
                "carried array of the scan $(s.states)")
        end
    end
    return nothing
end

# In-graph name of a dar trajectory's innovation slice
# (`_ppl_dar_z_<state>`, length `n_obs - 1`). Reserved-prefix validation
# guarantees no user name collides with it; the state name itself binds
# the emitter's `scan(...)` reconstruction.
function _check_name_hygiene(n::Symbol)
    startswith(string(n), "_ppl_") && _fail(
        :plan,
        "name $n uses the reserved _ppl_ prefix (transform intermediates)",
    )
    n in RESERVED_NODES && _fail(
        :plan,
        "name $n collides with a canonical node (prior/likelihood/log_jacobian/posterior/unconstrained)",
    )
    return nothing
end

function _validate_column_names(plan::StructuralPlan)
    # Derived responses bind-materialize into the columns (their bound
    # values ARE the response data), so response-named derived columns
    # are exempt from the overlap rule; every other derived name still
    # collides (a caller column the model derives is a shadowing bug).
    # Module data definitions bind-materialize under their own names too.
    computed = _bound_module_data_names(plan)
    declared = _structural(plan, (:declared_names,); columns = :none, fresh = false) do
        resps = Set{Symbol}(_derived_response_names(plan))
        union([p.name for p in plan.parameters],
            [a.name for a in plan.assignments],
            [d.name for d in plan.derived if d.name ∉ resps],
            [p.name for p in plan.plate_parameters],
            _array_names(plan))
    end
    col_overlap = filter(n -> haskey(plan.columns, n) && n ∉ computed, declared)
    isempty(col_overlap) || _fail(
        :plan,
        "parameter/assignment/derived/plate names collide with raw columns: $(join(col_overlap, ", "))",
    )
    for n in keys(plan.columns)
        _check_name_hygiene(n)
    end
    return nothing
end

function _validate_assignments_structure(plan::StructuralPlan)
    for a in plan.assignments
        _collect_assignment_refs!(Symbol[], a.expr, plan, a.label, false)
    end
    return nothing
end

# Each definition's reads and placements, walked once per structure; the
# walk's value tests run on every binding (`_data_checks`).
_validate_definitions_data(plan::StructuralPlan) =
    _data_checks(plan, (:definitions_data,)) do
        _validate_assignments_data(plan)
        _validate_vector_data(plan)
    end

function _validate_assignments_data(plan::StructuralPlan)
    for a in plan.assignments
        refs = Symbol[]
        _collect_assignment_refs!(refs, a.expr, plan, a.label, true)
        for r in refs
            r in _all_name_set(plan) ||
                _fail(a.label, "assignment references unknown name $r")
        end
    end
    return nothing
end

# The definitions `.~` statements observe as responses, whatever law
# observes them: a built-in family (`plan.responses`, which lowering admits
# only over definitions reading data) or a caller-owned sampling law
# (`plan.external_observations`) over a definition reading only data.
# Binding evaluates each once and validates it as the response
# (`_materialize_derived_responses!`), exactly like the same value bound as
# data. A caller-owned law observing a parameter-dependent definition
# reads it in the graph instead.
_derived_response_names(plan::StructuralPlan)::Vector{Symbol} = _structural(
    () -> _uncached_derived_response_names(plan), plan, (:derived_response_names,);
    columns = :none)

function _uncached_derived_response_names(plan::StructuralPlan)
    names = Symbol[r.response for r in plan.responses
        if _is_derived(plan, r.response)]
    known = _all_name_set(plan)
    for p in plan.external_observations, nm in _external_observation_names(p)
        _is_derived(plan, nm) &&
            _reads_data_only(plan, nm, known, Set{Symbol}()) &&
            push!(names, nm)
    end
    return unique!(names)
end

# A derived column whose value `bind_data` checks rather than its
# expression's shape: a data-only module value read per observation (its
# length or row count), or a derived response, which binding evaluates
# and validates as the response (`_materialize_derived_responses!`).
_bind_checked_derived(plan::StructuralPlan, name::Symbol) =
    _is_bind_data_derived(plan, name) || name in _derived_response_names(plan)

function _validate_vector_structure(plan::StructuralPlan)
    for d in plan.derived
        _validate_vector_alias(d, plan, false)
        d.expr isa Symbol && continue
        refs = Symbol[]
        _collect_vector_refs!(refs, d.expr, plan, d.label, false)
        _is_vector_valued(d.expr, plan) || _bind_checked_derived(plan, d.name) ||
            _fail(d.label, "derived column is scalar-valued — write it as " *
                "a scalar assignment instead")
    end
    return nothing
end

function _validate_vector_data(plan::StructuralPlan)
    for d in plan.derived
        _validate_vector_alias(d, plan, true)
        d.expr isa Symbol && continue
        refs = Symbol[]
        _collect_vector_refs!(refs, d.expr, plan, d.label, true)
        for r in refs
            r in _all_name_set(plan) ||
                _fail(d.label, "derived column references unknown name $r")
        end
        _is_vector_valued(d.expr, plan) || _bind_checked_derived(plan, d.name) ||
            _fail(d.label, "derived column is scalar-valued — write it as " *
                "a scalar assignment instead")
    end
    return nothing
end

# A column alias preserves its column shape. A derived observation may
# instead score one whole scalar, just like a non-alias scalar expression.
function _validate_vector_alias(d::VectorAssignmentSpec, plan, bound::Bool)
    d.expr isa Symbol || return nothing
    target = d.expr
    any(s -> _symbol_in(target, s.states), plan.scans) && return nothing
    _is_derived(plan, target) && return nothing
    target in _union_name_set(plan) && !_bind_checked_derived(plan, d.name) &&
        _fail(d.label, "alias target $target is a scalar name — aliases " *
                       "take columns only")
    bound || return nothing
    haskey(plan.columns, target) ||
        _fail(d.label, "derived column aliases unknown column $target")
    return nothing
end

# `_structural` returns its cached value untyped, so each accessor declares the
# type its analysis returns: an untyped `union`/`setdiff` on the result takes
# Base's generic `AbstractVector` path, which any package adding a `lastindex`
# method invalidates (JSON 1.x; snag downstream-workl-75f8cba4).
_union_names(plan::StructuralPlan)::Vector{Symbol} = _structural(plan, (:union_names,);
        columns = :none) do
    union([p.name for p in plan.parameters], [a.name for a in plan.assignments])
end
# The same names as a set, shared: callers only test membership.
_union_name_set(plan::StructuralPlan) = _structural_set(plan, (:union_name_set,);
    columns = :none, fresh = false) do
    Set{Symbol}(_union_names(plan))
end

"""Full name table: scalar names plus derived columns plus per-cell latent
(plate) parameter VECTORS (dependency edges and bind-time reference checks
admit all; sampled-arg positions stay scalar-only via [`_union_names`](@ref),
so a scalar arg can never reference a latent vector)."""
_all_names(plan::StructuralPlan)::Vector{Symbol} = _structural(plan, (:all_names,);
        columns = :none) do
    union(_union_names(plan), [d.name for d in plan.derived],
        [p.name for p in plan.plate_parameters], _vector_value_names(plan),
        _array_names(plan), [a for s in plan.scans for a in s.states])
end
# The same names as a set, shared: callers only test membership.
_all_name_set(plan::StructuralPlan) = _structural_set(plan, (:all_name_set,);
    columns = :none, fresh = false) do
    Set{Symbol}(_all_names(plan))
end

"""Vector-parameter names (simplexes, cutpoints, …): model-level array values
that definitions may read whole (`cumsum(vcat(0.0, zeta))`), never scalars."""
_vector_value_names(plan::StructuralPlan) =
    [v.name for v in plan.vector_parameters]

# Every name the expression reads is a model-level value (parameter,
# assignment, vector parameter) — no column, derived column or unknown name.
function _model_level_expr(ex, plan::StructuralPlan)
    known = union(Set{Symbol}(_union_names(plan)),
        Set{Symbol}(_vector_value_names(plan)))
    syms = _expr_value_symbols(ex)
    return !isempty(syms) && all(s -> s in known, syms)
end

_is_derived(plan::StructuralPlan, name::Symbol) =
    any(d -> d.name === name, plan.derived)

_is_plate_param(plan::StructuralPlan, name::Symbol) =
    any(p -> p.name === name, plan.plate_parameters)

# With bound=false (structure), bare Symbols are opaque refs and column
# checks are skipped — classification needs columns. With bound=true, bare
# columns fail (row-varying outside a reduction) and reduction args must be
# bound columns or derived names. Derived names are known in both states,
# so derived-outside-a-reduction fails at structure already.
# `(name = value,)` stores a NamedTuple key, not a model assignment/read.
_tuple_field_value(ex) = Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol ?
    ex.args[2] : ex

# A named tuple literal's fields, `name => value expression` in order:
# `(a = x, b = y)`, `(; a = x)`, and the shorthand `(; a)` for `a = a`.
# `nothing` for a positional tuple.
function _named_tuple_fields(ex::Expr)
    fields = Pair{Symbol,Any}[]
    for a in ex.args
        if Meta.isexpr(a, :(=), 2) && a.args[1] isa Symbol
            push!(fields, a.args[1] => a.args[2])
        elseif Meta.isexpr(a, :parameters)
            for p in a.args
                if Meta.isexpr(p, :kw, 2) && p.args[1] isa Symbol
                    push!(fields, p.args[1] => p.args[2])
                elseif p isa Symbol
                    push!(fields, p => p)
                else
                    return nothing
                end
            end
        else
            return nothing
        end
    end
    return isempty(fields) ? nothing : fields
end

function _collect_assignment_refs!(refs, ex, plan, label, bound::Bool)
    ex isa Number && return nothing
    ex isa LineNumberNode && return nothing
    # A module constant (`LinearAlgebra.I`, functions as values) is a value,
    # never a plan name.
    ex isa GlobalRef && return nothing
    _is_lazy_value(ex) && return _collect_lazy_refs!(refs, ex, plan, label, bound)
    _is_plate_column_expr(ex) &&
        return _collect_plate_column_refs!(refs, ex, plan, label, bound)
    _is_matrix_math(ex, plan) &&
        return _collect_opaque_refs!(refs, ex, plan, label, bound)
    # Expressions over declared array parameters (`phi[1]`, `sd .* z`,
    # `sum(z)`) follow the array-value vocabulary (`arrays.jl`).
    _mentions_array(ex, plan) &&
        return _collect_array_value_refs!(refs, ex, plan, label, bound)
    if ex isa Symbol
        _is_derived(plan, ex) && _fail(
            label,
            "$ex is a derived column: reference it inside reductions " *
            "(`mean($ex)`) or elementwise in a derived definition " *
            "(`log.($ex)`-style); scalar positions take scalars",
        )
        # (A bound model-level data value — an assignment evaluated at
        # bind — is a column entry but no observation column.)
        # A raw whole-value input is a bound operand, not a graph node.
        bound && haskey(plan.columns, ex) &&
            ex in _bound_model_level_input_set(plan) && return nothing
        bound && haskey(plan.columns, ex) &&
            !any(a -> a.name === ex, plan.assignments) && _fail(
            label,
            "row-varying column $ex outside a reduction (derive it " *
            "elementwise in a `name = ...` definition, e.g. `log.($ex)`)",
        )
        push!(refs, ex)
        return nothing
    end
    ex isa Expr || _fail(label, "unsupported literal $(repr(ex)) (numeric literals only)")
    head = ex.head
    if head === :call
        fn = ex.args[1]
        if fn isa GlobalRef || _constructed_endpoint_head(fn)
            # Module functions and constructed endpoints take whole values.
            _collect_opaque_refs!(refs, ex, plan, label, bound)
            return nothing
        end
        if fn isa Symbol && fn in ELEMENTWISE_OPS
            # Broadcasting over model-level operands stays model-level; a
            # bare column operand still fails as row-varying below.
            for arg in ex.args[2:end]
                _collect_assignment_refs!(refs, arg, plan, label, bound)
            end
            return nothing
        end
        fn isa Symbol && startswith(string(fn), ".") && _fail(
            label,
            "dotted subexpression `$(repr(ex))` is row-varying — stage it " *
            "as its own derived `name = ...` first",
        )
        fn isa Symbol && fn in ASSIGNMENT_FNS ||
            _fail(label, "function $fn not in the slice-1 assignment allowlist")
        if _symbol_in(fn, REDUCTION_FNS)
            length(ex.args) == 2 || _fail(
                label,
                "reduction $fn takes exactly one bare column or derived name",
            )
            arg = ex.args[2]
            # A reduction of a module call's whole value is plain Julia
            # (`maximum(hsgp_rho_floors(lambda))`), like the call itself.
            if _is_module_value_call(arg)
                _collect_opaque_refs!(refs, arg, plan, label, bound)
                return nothing
            end
            # A reduction of a model-level value is plain Julia
            # (`sum(zeta)`, `sum(abs2.(w))`); over a column it stays a bare
            # name (nested column transforms stage as their own definition).
            if _model_level_expr(arg, plan)
                _collect_assignment_refs!(refs, arg, plan, label, bound)
                return nothing
            end
            if arg isa Expr
                _collect_vector_refs!(refs, arg, plan, label, bound)
                return nothing
            end
            return _collect_vector_reduction!(refs, ex, plan, label, bound)
        end
        for arg in ex.args[2:end]
            _collect_assignment_refs!(refs, arg, plan, label, bound)
        end
        return nothing
    end
    if head === :. && length(ex.args) == 2 && ex.args[2] isa Expr &&
            ex.args[2].head === :tuple
        # Model-level broadcast (`tanh.(w)`, `f.(zeta, s)`): operands are
        # model-level values; a bare column operand fails as row-varying.
        for arg in ex.args[2].args
            _collect_assignment_refs!(refs, arg, plan, label, bound)
        end
        return nothing
    end
    head === :. && _fail(
        label,
        "broadcast expressions are row-varying — stage them as their own " *
        "derived `name = ...` first",
    )
    if head === :ref
        return _collect_model_value_ref!(refs, ex, plan, label, bound)
    end
    # Tuple fields hold whole Julia values, just as module-call arguments
    # do. A derived vector remains a vector when placed in a record.
    head === :tuple &&
        return _collect_opaque_refs!(refs, ex, plan, label, bound)
    if head === :vect
        for a in ex.args
            _collect_assignment_refs!(refs, a, plan, label, bound)
        end
        return nothing
    end
    return _fail(label, "unsupported expression head $head (pure calls only)")
end

# Indexing a model-level value, or one element of a column, has the same
# meaning inside a scalar assignment and an array expression. Declared
# arrays keep their axis validation; other values keep ordinary Julia reads.
function _collect_model_value_ref!(refs, ex::Expr, plan, label, bound::Bool)
    # Opaque result shapes cannot bypass the existing data-only index check.
    length(ex.args) == 2 && _check_gather_index(ex, plan, label, false)
    _collect_array_ref!(refs, ex, plan, label, bound;
        allow_gather=false) && return nothing
    obj = ex.args[1]
    if obj isa Symbol && _is_derived(plan, obj)
        # A gather reads its gathered value whole, as a module call's
        # argument does: `effects[k]` with a model-level index `k` is the
        # same value as `vcat(effects[k])`, so naming it changes nothing.
        push!(refs, obj)
    elseif !(bound && obj isa Symbol && haskey(plan.columns, obj))
        _collect_assignment_refs!(refs, obj, plan, label, bound)
    end
    for i in ex.args[2:end]
        (i === :(:) || _is_endpoint_position(i)) && continue
        _collect_assignment_refs!(refs, i, plan, label, bound)
    end
    return nothing
end

# A lazy branch (`c ? a : b`, `if`/`elseif`, `&&`, `||`) in a definition is
# Julia's: its condition and its arms are whole values, and only the arm
# the condition selects runs. Like a module call's, its result is a value
# whose shape lowering does not guess.
_is_lazy_value(ex) = Meta.isexpr(ex, (:if, :elseif, :&&, :||))

# An arm may bind locals (`if c; t = 2a; t - a; else; -a; end`), which its
# later statements read. Julia's `if` opens no scope, so a local spelled
# like a model name or a data column would rebind it: refused, as a second
# assignment is.
function _collect_lazy_refs!(refs, ex, plan, label, bound::Bool)
    locals = _lazy_value_locals!(Set{Symbol}(), ex)
    taken = sort!(collect(filter(s -> s in _all_name_set(plan) ||
        haskey(plan.columns, s), locals)))
    isempty(taken) || _fail(label, "a branch arm assigns $(join(taken, ", ")), " *
        "which the model already names: a name is assigned once, so give the " *
        "local its own name")
    inner = Symbol[]
    _collect_opaque_refs!(inner, ex, plan, label, bound)
    for r in inner
        r in locals || push!(refs, r)
    end
    return nothing
end

function _lazy_value_locals!(out::Set{Symbol}, ex)
    ex isa Expr || return out
    # A function, comprehension or `let` scopes its own names.
    ex.head in (:->, :function, :let, :comprehension, :generator, :do) && return out
    if ex.head === :(=)
        _assigned_symbols!(out, ex.args[1])
        return _lazy_value_locals!(out, ex.args[2])
    end
    for a in ex.args
        # `(name = value,)` names a NamedTuple field, not a local.
        ex.head === :tuple && (a = _tuple_field_value(a))
        _lazy_value_locals!(out, a)
    end
    return out
end

_assigned_symbols!(out::Set{Symbol}, lhs::Symbol) = push!(out, lhs)
function _assigned_symbols!(out::Set{Symbol}, lhs::Expr)
    lhs.head === :tuple && foreach(a -> _assigned_symbols!(out, a), lhs.args)
    return out
end
_assigned_symbols!(out::Set{Symbol}, lhs) = out

# Arguments of a module function call (functions as values) are whole
# Julia values: columns, derived columns, parameters, assignments and
# vector parameters alike, in any expression. Collects the plan names read
# (bound columns are inputs, not nodes); keyword names and function values
# are not reads.
function _collect_opaque_refs!(refs, ex, plan, label, bound::Bool)
    # An interpolated `nothing` or `missing` is Base's value, as its name is.
    ex isa Union{Number,LineNumberNode,GlobalRef,QuoteNode,String,Char,Nothing,Missing} &&
        return nothing
    if ex isa Symbol
        # `:` in a positional read (`Z[:, 1]`) is a whole axis, and `end`
        # / `begin` a position (`Z[end, 1]`), not a name.
        (ex === :(:) || _is_endpoint(ex)) && return nothing
        bound && haskey(plan.columns, ex) && return nothing
        push!(refs, ex)
        return nothing
    end
    ex isa Expr || _fail(label, "unsupported literal $(repr(ex)) in a " *
                                "module function call")
    if ex.head === :kw && length(ex.args) == 2
        return _collect_opaque_refs!(refs, ex.args[2], plan, label, bound)
    end
    # A function written in the argument (`(i,) -> w[i]`, a `do` block's), a
    # `let` and a generator bind their own names: only what they read from
    # outside is a read of the model.
    if _is_scope_expr(ex)
        reads = _scope_reads!(Set{Symbol}(), ex) do set, e
            inner = Symbol[]
            _collect_opaque_refs!(inner, e, plan, label, bound)
            union!(set, inner)
        end
        append!(refs, sort!(collect(reads)))
        return nothing
    end
    if _constructed_endpoint_call(ex)
        for a in ex.args[1].args[1].args[2:end]
            _collect_opaque_refs!(refs, a, plan, label, bound)
        end
    end
    args = ex.head === :call ? ex.args[2:end] : ex.args
    if ex.head === :. && length(ex.args) == 2 && ex.args[2] isa Expr &&
            ex.args[2].head === :tuple
        args = ex.args[2].args
    end
    for a in args
        ex.head === :tuple && (a = _tuple_field_value(a))
        _collect_opaque_refs!(refs, a, plan, label, bound)
    end
    return nothing
end

# Gathers may read data or integer parameters as indices. Derived expressions
# over them retain Julia's runtime index checks; real parameters are not indices.
function _check_gather_index(ex::Expr, plan::StructuralPlan, label,
        bound::Bool)
    idx = ex.args[2]
    names = _all_name_set(plan)
    for s in _expr_value_symbols(idx)
        _reads_integer_index(plan, s, names, Set{Symbol}()) || _fail(label,
            "gather `$(repr(ex))` indexes by $s, which reads a real-valued " *
            "parameter; indices must be integers")
    end
    bound && idx isa Symbol && _data_check(plan) do plan
        # Bound or computed at binding, an index holding one array per entry
        # (`rows[i]` read in a whole-column `@plate` cell) is no Julia index.
        _holds_arrays(get(plan.columns, idx, nothing)) &&
            _fail(label, "gather index $idx holds one array per entry, which a " *
                "gather `$(repr(ex))` cannot index by. " * _array_entry_lowering_hint(idx))
        if haskey(plan.columns, idx) && !(idx in names)
            col = _vector_column(plan.columns, idx, label, "gather index")
            (eltype(col) <: Integer && eltype(col) !== Bool) || _fail(label,
                "gather index $idx must hold integer positions, got eltype " *
                "$(eltype(col))")
        end
    end
    return nothing
end

function _reads_integer_index(plan::StructuralPlan, s::Symbol, names, active::Set{Symbol})
    s in names || return true
    s in active && return false
    any(p -> p.name === s && _integer_parameter(p),
        (plan.parameters..., plan.array_parameters..., plan.plate_parameters...)) && return true
    i = findfirst(d -> d.name === s, plan.derived)
    j = findfirst(a -> a.name === s, plan.assignments)
    defn = i !== nothing ? plan.derived[i].expr :
        j !== nothing ? plan.assignments[j].expr : nothing
    defn === nothing && return false
    push!(active, s)
    ok = all(t -> _reads_integer_index(plan, t, names, active), _expr_value_symbols(defn))
    delete!(active, s)
    return ok
end

# `s` names data alone: a raw column (any name the plan does not define),
# or a definition whose expression reads only such names.
function _reads_data_only(plan::StructuralPlan, s::Symbol, names,
        active::Set{Symbol})
    s in names || return true
    s in active && return false
    i = findfirst(d -> d.name === s, plan.derived)
    j = findfirst(a -> a.name === s, plan.assignments)
    defn = i !== nothing ? plan.derived[i].expr :
        j !== nothing ? plan.assignments[j].expr : nothing
    defn === nothing && return false  # a parameter or latent
    push!(active, s)
    ok = all(t -> _reads_data_only(plan, t, names, active),
        _expr_value_symbols(defn))
    pop!(active, s)
    return ok
end

# Elementwise walker for derived columns (contract v3). Vector mode admits
# dotted operators, dotted math, `ifelse`, reductions over bare names, and
# bare names/literals; scalar subterms (undotted allowlist calls) delegate
# to the scalar collector. With bound=true, direct column references in
# math positions must be numeric and bare-Symbol `ifelse` conditions must be
# Bool columns.
# An array-cell plate column (a derived column's right-hand side
# `plate(lanes..., Ref(shared)...) do args...; cell; end`, one value per
# index — `_plate_column_expr` in the surface): the inputs are graph
# values; the cell body is RK's to plan. Lanes are data columns or the
# level codes `_ppl_codes(g, h)` of column `g` on `levels(h)`.
_is_plate_column_expr(ex) = ex isa Expr && ex.head === :do &&
    length(ex.args) == 2 && ex.args[1] isa Expr && ex.args[1].head === :call &&
    !isempty(ex.args[1].args) && ex.args[1].args[1] in (:plate, GlobalRef(ReactiveKernels, :plate))

# Level plate columns are array values with a declared level axis. Keep
# that provenance in the first input until the generator binds the axis.
function _level_plate_axis(ex)
    _is_plate_column_expr(ex) || return nothing
    inp = ex.args[1].args[2]
    return inp isa Expr && inp.head === :call && length(inp.args) == 2 &&
        inp.args[1] === :_ppl_level_indices ? inp.args[2] : nothing
end

# A selected observation plate (`_desugar_selected_plate`) iterates
# `Base.collect(indices)`: its column holds one value per authored index, in
# loop order. Keep that provenance in the first input, like a level axis.
function _selected_plate_indices(ex)
    _is_plate_column_expr(ex) || return nothing
    inp = ex.args[1].args[2]
    return Meta.isexpr(inp, :call, 2) && inp.args[1] == GlobalRef(Base, :collect) ?
        inp.args[2] : nothing
end

# The authored spelling of resolved indices: lowering resolves a plate's
# iterator in the model module (`Base.eachindex(y)`), while a response range
# keeps the authored `eachindex(y)`. Base's own names read back bare, so the
# two spellings of one iterator compare equal.
_authored_spelling(ex) = ex
_authored_spelling(ex::GlobalRef) = ex.mod === Base ? ex.name : ex
_authored_spelling(ex::Expr) =
    Expr(ex.head, Any[_authored_spelling(a) for a in ex.args]...)

function _collect_plate_column_refs!(refs, ex, plan, label, bound::Bool)
    known = union(_union_names(plan), _vector_value_names(plan),
        Set{Symbol}(d.name for d in plan.derived),
        Set{Symbol}(p.name for p in plan.array_parameters),
        Set{Symbol}(p.name for p in plan.plate_parameters),
        Set{Symbol}(a for s in plan.scans for a in s.states))
    for inp in ex.args[1].args[2:end]
        if Meta.isexpr(inp, :ref, 2) && inp.args[1] isa Expr &&
                inp.args[1].head === :call &&
                _symbol_in(inp.args[1].args[1], (:_ppl_codes, :_ppl_axis_codes))
            _collect_opaque_refs!(refs, inp.args[2], plan, label, bound)
            inp = inp.args[1]
        end
        if inp isa Symbol
            bound && !haskey(plan.columns, inp) && !(inp in known) &&
                _fail(label, "array plate column reads unknown name $inp")
            bound && haskey(plan.columns, inp) || push!(refs, inp)
        elseif inp isa Expr && inp.head === :call && inp.args[1] isa GlobalRef
            _collect_opaque_refs!(refs, inp, plan, label, bound)
        elseif inp isa Expr && inp.head === :call && length(inp.args) == 5 &&
                inp.args[1] === :_ppl_axis_codes
            # A definition's read (`_plate_column_gather_rewrite`): codes on
            # an inferred level axis, positions on any other.
            g, name, axis, n = inp.args[2:end]
            g isa Symbol && name isa Symbol && axis isa Int && n isa Int || _fail(label,
                "array plate axis codes take a column, array name, axis and index count")
            g, name, axis, n = g::Symbol, name::Symbol, axis::Int, n::Int
            axes = _gather_axes(plan, name)
            if axes !== nothing && length(axes) == n && _is_levels_dim(axes[axis])
                d = axes[axis]
                bound && _data_check(plan) do plan
                    _validate_gather_axis(plan, name, label, d, g)
                end
            else
                bound && !_symbol_haskey(plan.columns, g) && !_symbol_in(g, known) &&
                    _fail(label, "array plate column reads unknown name $g")
                bound && _symbol_haskey(plan.columns, g) || push!(refs, g)
            end
        elseif inp isa Expr && inp.head === :call && length(inp.args) == 4 &&
                inp.args[1] === :_ppl_axis_codes
            g, name, axis = inp.args[2:end]
            g isa Symbol && name isa Symbol && axis isa Int || _fail(label,
                "array plate axis codes take a column, array name and axis")
            axes = _gather_axes(plan, name)
            axes !== nothing && 1 <= axis <= length(axes) || _fail(label,
                "array plate codes address an unknown axis of $name")
            d = axes[axis]
            bound && _data_check(plan) do plan
                _validate_gather_axis(plan, name, label, d, g)
            end
        elseif inp isa Expr && inp.head === :call && length(inp.args) == 4 &&
                inp.args[1] === :_ppl_level_gather
            nm, g, ld = inp.args[2:end]
            axs = _gather_axes(plan, nm)
            axs !== nothing && ld isa Int && 1 <= ld <= length(axs) &&
                _is_levels_dim(axs[ld]) || _fail(label,
                    "array plate column cannot align $(repr(inp))")
            push!(refs, nm)
            # levels(g) includes unused categorical pool members too;
            # validate every cell label rather than only observed g rows.
            d = axs[ld]
            bound && _data_check(plan) do plan
                _validate_level_gather(plan, nm, label, d, g,
                    _array_axis_levels(plan, nm, label, g))
            end
        elseif inp isa Expr && inp.head === :call &&
                ((length(inp.args) == 3 && inp.args[1] === :_ppl_codes) ||
                 (length(inp.args) == 2 && _symbol_in(inp.args[1],
                    (:_ppl_level_indices, :_ppl_level_values))))
            for c in inp.args[2:end]
                c isa Symbol || _fail(label, "array plate column codes " *
                    "take data columns, got $(repr(c))")
                bound && !haskey(plan.columns, c) && _fail(label,
                    "array plate column codes read unknown column $c")
            end
        else
            _fail(label, "array plate column input $(repr(inp)) is not a " *
                "column, aligned level values or level codes")
        end
    end
    # The cell reads every other model value whole, by closing over it.
    for nm in _plate_column_captures(ex)
        bound && !haskey(plan.columns, nm) && !(nm in known) &&
            _fail(label, "array plate column reads unknown name $nm")
    end
    return nothing
end

function _collect_vector_refs!(refs, ex, plan, label, bound::Bool)
    ex isa Number && return nothing
    ex isa LineNumberNode && return nothing
    ex isa GlobalRef && return nothing  # a module constant
    if ex isa Symbol
        # Per-cell latent (plate) parameters are vectors, so a derived column
        # may transform one (`theta = mu .+ tau .* z`) — the non-centered shape.
        if _is_derived(plan, ex) || _is_plate_param(plan, ex) ||
                any(s -> ex in s.states, plan.scans) ||
                ex in _union_name_set(plan) || ex in _vector_value_names(plan) ||
                _is_array_param(plan, ex)
            push!(refs, ex)
            return nothing
        end
        bound || return nothing
        haskey(plan.columns, ex) && return nothing
        return _fail(label, "derived column references unknown name $ex")
    end
    ex isa Expr || _fail(label, "unsupported literal $(repr(ex)) (numeric literals only)")
    head = ex.head
    if _is_plate_column_expr(ex)
        return _collect_plate_column_refs!(refs, ex, plan, label, bound)
    end
    if head === :call
        fn = ex.args[1]
        _is_matrix_math(ex, plan) &&
            return _collect_opaque_refs!(refs, ex, plan, label, bound)
        _is_data_matvec(ex, plan) &&
            return _collect_data_matvec!(refs, ex, plan, label, bound)
        if _is_computed_row_product(ex, plan)
            bound && _check_whole_product!(ex, plan, label)
            _collect_vector_refs!(refs, ex.args[2], plan, label, bound)
            _collect_opaque_refs!(refs, ex.args[3], plan, label, bound)
            return nothing
        end
        if fn isa GlobalRef
            # An undotted module call inside a column expression is a
            # model-level subterm over whole values.
            _collect_opaque_refs!(refs, ex, plan, label, bound)
            return nothing
        end
        if fn isa Symbol && fn in ELEMENTWISE_OPS
            _check_numeric_position!(ex.args[2:end], plan, label, bound)
            for arg in ex.args[2:end]
                _collect_vector_refs!(refs, arg, plan, label, bound)
            end
            return nothing
        end
        if fn isa Symbol && fn in REDUCTION_FNS
            _collect_vector_reduction!(refs, ex, plan, label, bound)
            return nothing
        end
        if fn isa Symbol && fn in ASSIGNMENT_FNS
            for arg in ex.args[2:end]
                _collect_assignment_refs!(refs, arg, plan, label, bound)
            end
            return nothing
        end
        fn isa Symbol && startswith(string(fn), ".") &&
            _fail(label, "dotted operator $fn is not in the slice-1 " *
                         "elementwise vocabulary")
        return _fail(label, "call `$fn` is not in the slice-1 elementwise " *
                            "vocabulary — arbitrary Julia functions are " *
                            "planned (no-@deffun-ceremony direction) but need " *
                            "IR/contract growth")
    end
    head === :. && return _collect_vector_dot!(refs, ex, plan, label, bound)
    if head === Symbol("'") && length(ex.args) == 1
        # Julia's adjoint: `alpha1'` turns a model-level vector into a 1×J
        # row that broadcasts against a per-observation N×J value.
        _collect_vector_refs!(refs, ex.args[1], plan, label, bound)
        return nothing
    end
    if _is_observation_slice(plan, ex)
        # `P[:, 1]` keeps every row of a per-observation value: n_obs.
        _collect_vector_refs!(refs, ex.args[1], plan, label, bound)
        return nothing
    end
    _is_row_gather(plan, ex) && _fail(label, "`$(repr(ex))` is one row " *
        "per observation (a matrix) — multiply it by a vector " *
        "(`$(repr(ex)) * v`) or read one column (`$(ex.args[1])[$(ex.args[2]), 1]`)")
    head === :ref && _collect_array_ref!(refs, ex, plan, label, bound;
        allow_gather = true) && return nothing
    if head === :ref && length(ex.args) == 2
        # Gather (`cum[c]`): a whole model-level value indexed by a
        # row-varying integer column keeps n_obs.
        _check_gather_index(ex, plan, label, bound)
        _collect_opaque_refs!(refs, ex.args[1], plan, label, bound)
        _collect_vector_refs!(refs, ex.args[2], plan, label, bound)
        return nothing
    end
    head === :ref && return _fail(label, "indexing changes length — " *
                                          "derived columns keep n_obs " *
                                          "(gathers take one row-varying " *
                                          "index: `v[c]`)")
    # A tuple literal is one whole value, as a vector literal (`Base.vect`,
    # a module call) is: `sum((a, b))` reduces it, and its fields, named or
    # not, hold whole values (`_collect_opaque_refs!`).
    head === :tuple && return _collect_opaque_refs!(refs, ex, plan, label, bound)
    head === :(=) && return _fail(label, "nested assignment does not lower")
    return _fail(label, "unsupported expression head $head in a vector expression")
end

function _collect_vector_reduction!(refs, ex, plan, label, bound::Bool)
    fn = ex.args[1]
    length(ex.args) == 2 || _fail(
        label,
        "reduction $fn takes exactly one bare column or derived name",
    )
    arg = ex.args[2]
    if arg isa Expr
        _collect_vector_refs!(refs, arg, plan, label, bound)
        return nothing
    end
    arg isa Symbol || _fail(
        label,
        "reduction $fn argument must be a bare column or derived name " *
        "(stage nested transforms as their own `name = ...` first)",
    )
    # Reductions read a graph value whole, including latent plate vectors,
    # declared arrays and scan states. Keep its dependency edge just as for
    # a derived value; its observation axis is irrelevant to the reduction.
    if arg in _all_name_set(plan)
        push!(refs, arg)
        return nothing
    end
    (!bound || haskey(plan.columns, arg)) || _fail(
        label,
        "reduction $fn argument $arg is not a bound column or derived name",
    )
    return nothing
end

function _collect_vector_dot!(refs, ex, plan, label, bound::Bool)
    length(ex.args) == 2 && ex.args[1] isa Union{Symbol,GlobalRef} &&
        ex.args[2] isa Expr && ex.args[2].head === :tuple ||
        return _fail(label, "field access does not lower in vector " *
                            "expressions (dotted calls take `f.(...)`)")
    f = ex.args[1]
    args = ex.args[2].args
    if f isa GlobalRef
        # Module function broadcast (functions as values): elementwise over
        # its operands, any arity.
        for arg in args
            _collect_vector_refs!(refs, arg, plan, label, bound)
        end
        return nothing
    end
    if f === :ifelse
        length(args) == 3 ||
            _fail(label, "`ifelse` takes `ifelse.(condition, x, y)`")
        _collect_vector_condition!(refs, args[1], plan, label, bound)
        for arg in args[2:end]
            _collect_vector_refs!(refs, arg, plan, label, bound)
        end
        return nothing
    end
    _symbol_in(f, ELEMENTWISE_FNS) || return _fail(
        label,
        "`$f.` is not in the slice-1 elementwise vocabulary — arbitrary " *
        "Julia functions are planned (no-@deffun-ceremony direction) but " *
        "need IR/contract growth",
    )
    length(args) == _elementwise_arity(f) || _fail(label, "`$f.` takes " *
        "exactly $(_elementwise_arity(f) == 2 ? "two arguments" :
            "one argument")")
    _check_numeric_position!(args, plan, label, bound)
    for arg in args
        _collect_vector_refs!(refs, arg, plan, label, bound)
    end
    return nothing
end

function _collect_vector_condition!(refs, ex, plan, label, bound::Bool)
    if ex isa Expr && ex.head === :call && !isempty(ex.args) &&
            _symbol_in(ex.args[1], ELEMENTWISE_COMPARISONS)
        return _collect_vector_refs!(refs, ex, plan, label, bound)
    end
    ex isa Symbol || return _fail(label, "`ifelse` condition must be a " *
                                          "comparison (`x .< y`) or a bare " *
                                          "Bool column / scalar name")
    _is_derived(plan, ex) && return _fail(
        label,
        "`ifelse` condition over the derived column $ex needs static Bool " *
        "knowledge — inline the comparison",
    )
    if bound && haskey(plan.columns, ex)
        _data_check(plan) do plan
            condcol =
                _vector_column(plan.columns, ex, label, "ifelse condition column")
            eltype(condcol) === Bool ||
                _fail(label, "`ifelse` condition column $ex must be Bool")
        end
        return nothing
    end
    push!(refs, ex)
    return nothing
end

# A column's elements are real numbers. Type tests rather than an `eltype`
# call keep this check concretely inferred.
_is_real_column(col) = col isa Real || col isa AbstractArray{<:Real}

# Direct column references in math positions must be numeric (derived and
# nested references are validated where they resolve).
function _check_numeric_position!(args, plan, label, bound::Bool)
    bound || return nothing
    for arg in args
        arg isa Symbol && haskey(plan.columns, arg) || continue
        _data_check(plan) do plan
            col = plan.columns[arg::Symbol]
            _holds_arrays(col) && _fail(label, "column $arg holds one array per " *
                "entry, which whole-column elementwise math cannot read. " *
                _array_entry_lowering_hint(arg))
            _is_real_column(col) ||
                _fail(label, "column $arg is not numeric (elementwise math " *
                             "needs numeric columns)")
        end
    end
    return nothing
end

# A `@plate` cell reading data that holds one array per index runs once per
# index only when lowering saw the values: names alone carry no shape.
_array_entry_lowering_hint(c) = "A `@plate` cell that reads `$c[i]` means " *
    "one iteration of its loop when the model is lowered with the data " *
    "values (`lower_rkppl(ast, data)` or the model call), also when `$c` is " *
    "a definition reading only data; lowering from data names alone cannot " *
    "see that `$c` holds arrays"

# A derived column must be row-varying by value: some column-or-derived
# reference in a length-propagating position. Dotted forms propagate,
# reductions and scalar calls collapse; unbound unknown symbols count as
# (possibly-column) evidence and resolve at bind.
function _is_vector_valued(ex, plan::StructuralPlan)
    _is_plate_column_expr(ex) && return true
    ex isa Symbol && return !(ex in _union_name_set(plan) ||
        ex in _vector_value_names(plan)) && !_is_array_param(plan, ex)
    _is_observation_slice(plan, ex) && return true
    ex isa Expr && ex.head === :ref && ex.args[1] isa Symbol &&
        (_is_array_param(plan, ex.args[1]) ||
            _is_array_assignment(plan, ex.args[1])) &&
        return _array_index_kind(plan, ex) === :gather &&
            all(i -> i isa Int || _is_endpoint_position(i) ||
                _is_row_index(plan, i), ex.args[2:end])
    ex isa Number && return false
    ex isa LineNumberNode && return false
    ex isa Expr || return false
    head = ex.head
    head === :ref && length(ex.args) == 2 &&
        return _literal_row_range(ex.args[2]) || _is_vector_valued(ex.args[2], plan)
    if head === :call
        isempty(ex.args) && return false
        _is_matrix_math(ex, plan) && return true
        fn = ex.args[1]
        fn === GlobalRef(Base, :hcat) && return length(ex.args) > 1
        fn isa GlobalRef && return false  # undotted module call: model-level
        if fn === :* && length(ex.args) == 3 &&
                _observation_matrix_gather(ex.args[2], plan) &&
                _model_vector_value(ex.args[3], plan)
            # A gathered N×K array times a model-level K-vector is an
            # observation vector, although neither operand is a vector
            # column on its own.
            return true
        end
        _symbol_in(fn, REDUCTION_FNS) && return false
        fn isa Symbol && (fn in ELEMENTWISE_OPS || fn in ASSIGNMENT_FNS) &&
            return any(a -> _is_vector_valued(a, plan), ex.args[2:end])
        return false
    end
    if head === :.
        length(ex.args) == 2 && ex.args[2] isa Expr &&
            ex.args[2].head === :tuple ||
            return false
        return any(a -> _is_vector_valued(a, plan), ex.args[2].args)
    end
    return false
end

# Matrix values retain Julia's whole-value arithmetic even when a matrix
# definition is stored in the observation-column table. This shape test
# never evaluates live values or changes their dimensions.
function _is_matrix_value(ex, plan::StructuralPlan, active = Set{Symbol}())
    if ex isa Symbol
        haskey(plan.columns, ex) && return plan.columns[ex] isa AbstractMatrix
        ex in active && return false
        i = findfirst(d -> d.name === ex, plan.derived)
        j = findfirst(a -> a.name === ex, plan.assignments)
        rhs = i !== nothing ? plan.derived[i].expr :
            j !== nothing ? plan.assignments[j].expr : nothing
        rhs === nothing && return false
        push!(active, ex)
        result = _is_matrix_value(rhs, plan, active)
        delete!(active, ex)
        return result
    end
    ex isa Expr || return false
    ex.head === :call && !isempty(ex.args) || return false
    fn = ex.args[1]
    fn === GlobalRef(Base, :hcat) && return length(ex.args) > 1
    _symbol_in(fn, (:+, :-, :*, :/, ELEMENTWISE_OPS...)) || return false
    return any(a -> _is_matrix_value(a, plan, active), ex.args[2:end])
end

# Base's `+`, `-`, `*` and `/`, the heads `_whole_arithmetic_calls` gives
# arithmetic over declared values. Beside a matrix value they are the
# whole-value arithmetic the bare operator already denotes there.
_base_arithmetic_head(fn) = fn isa GlobalRef && fn.mod === Base &&
    fn.name in (:+, :-, :*, :/)

_is_matrix_math(ex, plan) = ex isa Expr && ex.head === :call &&
    !isempty(ex.args) && (_symbol_in(ex.args[1], (:+, :-, :*, :/)) ||
        _base_arithmetic_head(ex.args[1])) &&
    any(a -> _is_matrix_value(a, plan), ex.args[2:end])

# `A[:, j]`: every row of a per-observation value (a derived column such
# as `P = X * B`, or a bound data matrix) at literal positions or `:` on
# its other axes. As in Julia, the leading `:` keeps the row axis.
function _is_observation_slice(plan::StructuralPlan, ex)
    ex isa Expr && ex.head === :ref && length(ex.args) >= 3 || return false
    base = ex.args[1]
    base isa Union{Symbol,Expr} && ex.args[2] === :(:) &&
        all(_is_position, ex.args[3:end]) || return false
    if base isa Symbol
        # A named `P = table[c, :]` has one row per observation too.
        i = findfirst(a -> a.name === base, plan.assignments)
        i !== nothing && _is_row_gather(plan, plan.assignments[i].expr) &&
            return true
    end
    return _is_vector_valued(base, plan)
end

function _observation_matrix_gather(ex, plan)
    return _is_row_gather(plan, ex)
end

function _model_vector_value(ex, plan)
    if ex isa Symbol
        _is_array_param(plan, ex) && return length(_array_param(plan, ex).dims) == 1
        return ex in _vector_value_names(plan)
    end
    ex isa Expr && ex.head === :ref || return false
    (_is_array_param(plan, ex.args[1]) ||
        _is_array_assignment(plan, ex.args[1])) || return false
    return count(isequal(:(:)), ex.args[2:end]) == 1 &&
        all(_is_position, ex.args[2:end])
end

function _validate_parameters(plan::StructuralPlan)
    names = _union_names(plan)
    for p in plan.parameters
        _validate_sampled_parameter(plan, p, names)
    end
    for p in plan.factors
        # A vector factor validates as the density of a value
        # (`_validate_factors`). A caller-owned factor scores a definition's
        # value as an observation does: it has no coordinate, hence no
        # geometry.
        p isa ArrayParameter && continue
        p.family === :external ?
            _validate_external_parameter(plan, p; observation = true) :
            _validate_sampled_parameter(plan, p, names)
    end
    return nothing
end

function _validate_sampled_parameter(plan::StructuralPlan, p::SampledParameter, names)
    if p.family === :external
        _validate_external_parameter(plan, p)
        return nothing
    end
    if p.family === :branch
        _validate_law_branches(plan, p, names)
        return nothing
    end
    observed_binomial = p.family === :binomial && p.name in plan.conditioned
    (observed_binomial || haskey(SAMPLED_ARITY, p.family)) || _fail(
        p.label,
        "sampled family $(p.family) not in the slice-1 set " *
        "($(join(sort!(collect(keys(SAMPLED_ARITY))), ", ")))",
    )
    arity = observed_binomial ? 2 : SAMPLED_ARITY[p.family]
    expected_keys = ntuple(i -> Symbol(:arg, i), arity)
    Tuple(keys(p.args)) === expected_keys || _fail(
        p.label,
        "family $(p.family) takes positional keys $expected_keys, " *
        "got $(Tuple(keys(p.args)))",
    )
    for (k, v) in pairs(p.args)
        v isa Number && continue
        v isa Symbol || _fail(
            p.label,
            "arg $k must be a literal or a parameter/assignment name",
        )
        _is_matrix_value(v, plan) && _fail(p.label,
            "arg $k references matrix value $v; $(p.family) takes scalar arguments")
        # Categorical consumes a whole probability vector, including a
        # sampled simplex, a derived vector or a bound data column.
        categorical_value = p.family === :categorical &&
            (v in _all_name_set(plan) || !isbound(plan) || haskey(plan.columns, v))
        (v in names || categorical_value || (observed_binomial && (!isbound(plan) || haskey(plan.columns,v)))) ||
            _fail(p.label, "arg $k references unknown name $v")
    end
    _validate_uniform_args(p.label, p.family, p.args)
    _validate_support_override(p.label, p.family, p.support_override, p.args)
    return nothing
end

# A law chosen by a condition: each condition names a value, each arm is a
# law as an ordinary declaration's is, and every arm has the one support that
# gives the parameter its transform. Supports compare as written, through
# the definitions they read (`x_lower = max(0, lo)` is `max(0.0, lo)`), so
# they agree for every binding of the program, not just the one at hand.
function _validate_law_branches(plan::StructuralPlan, p::SampledParameter, names)
    length(p.arms) >= 2 && last(last(p.arms)) isa SampledParameter &&
        first(last(p.arms)) === true || _fail(p.label,
        "a law chosen by a condition needs two or more laws, the last for when no condition holds")
    definitions = Dict{Symbol,Any}(a.name => a.expr for a in plan.assignments)
    canonical(support) = map(b -> _support_canonical(b, definitions), support)
    first_law = last(first(p.arms))
    support = canonical(_law_support(first_law))
    isequal(support, canonical(_law_support(p))) || _fail(p.label,
        "the support of a law chosen by a condition is its first law's")
    for (i, (condition, law)) in enumerate(p.arms)
        condition isa Bool || condition isa Symbol && condition in names ||
            _fail(p.label, "the condition `$condition` choosing the law of $(p.name) " *
                "names no value of the model")
        law.name === p.name || _fail(p.label, "an arm of $(p.name)'s law scores $(law.name)")
        _validate_sampled_parameter(plan, law, names)
        arm = canonical(_law_support(law))
        isequal(arm, support) || _fail(p.label, "the laws $(p.name) is chosen from " *
            "differ in support: $(_law_summary(first_law)) has support " *
            "$(_support_summary(support)), $(_law_summary(law)) has " *
            "$(_support_summary(arm)). Every law a condition chooses between needs the " *
            "same support, which gives $(p.name) its transform; `restricted(D, lo, hi)` " *
            "states a law's support")
    end
    return nothing
end

_law_summary(p::SampledParameter) = p.family === :branch ? "a law chosen by a condition" :
    "`$(p.family)($(join(values(p.args), ", ")))`" *
    (p.support_override === nothing ? "" : p.support_override === :positive ? " (half)" :
        " $(p.support_override[1]) to ($(join(_support_args(p.support_override), ", ")))")
_support_summary((lo, hi)) = "($lo, $hi)"

# A continuous law's support as (lower, upper): its family's, narrowed by its
# support override. A bound the family's support clips (`restricted(
# LogNormal(m, s), lo, hi)`) is `max(0.0, lo)`, as the layout reads it.
function _law_support(p::SampledParameter)
    p.family === :branch && return _override_support(p.support_override)
    natural = get(SAMPLED_SUPPORT, p.family, nothing)
    lo, hi = natural === :real ? (-Inf, Inf) : natural === :positive ? (0.0, Inf) :
        natural === :unit ? (0.0, 1.0) :
        natural === :interval ? (p.args.arg1, p.args.arg2) :
        throw(ContractValidationError("[contract] the law $(p.family) of $(p.name) " *
            "has no continuous support"))
    ov = p.support_override
    ov === nothing && return (lo, hi)
    ov === :positive && return (_support_max(lo, 0.0), hi)
    _has_interval_bounds(ov) && return (_support_max(lo, ov[2]), _support_min(hi, ov[3]))
    throw(ContractValidationError("[contract] the support override $ov of $(p.name) " *
        "has no interval in a law chosen by a condition"))
end
_override_support(::Nothing) = (-Inf, Inf)
_override_support(ov) = ov === :positive ? (0.0, Inf) : (ov[2], ov[3])
# The support override of a law with support (lo, hi) on the real line.
_law_override((lo, hi)) = isequal((lo, hi), (-Inf, Inf)) ? nothing :
    isequal((lo, hi), (0.0, Inf)) ? :positive : (:restricted, lo, hi)
_support_max(a, b) = a isa Real && b isa Real ? Float64(max(a, b)) :
    isequal(a, -Inf) ? b : isequal(b, -Inf) ? a : Expr(:call, :max, a, b)
_support_min(a, b) = a isa Real && b isa Real ? Float64(min(a, b)) :
    isequal(a, Inf) ? b : isequal(b, Inf) ? a : Expr(:call, :min, a, b)

# A bound as the data it reads: definitions expanded, numbers as Float64,
# `max` and `min` of numbers folded and their operands ordered.
function _support_canonical(ex, definitions, seen = Set{Symbol}())
    ex isa Real && return Float64(ex)
    ex === :Inf && return Inf
    if ex isa Symbol
        haskey(definitions, ex) && !(ex in seen) || return ex
        return _support_canonical(definitions[ex], definitions, union(seen, (ex,)))
    end
    ex isa Expr || return ex
    if Meta.isexpr(ex, :call) && length(ex.args) == 2 && ex.args[2] === :Inf &&
            _symbol_in(ex.args[1], (:-, :+))
        return ex.args[1] === :- ? -Inf : Inf
    end
    # A call's function stays itself; one resolved to Base's binding (`max`
    # in the model's module) is that function's name.
    callee(f) = f isa GlobalRef && isdefined(Base, f.name) && isdefined(f.mod, f.name) &&
        getglobal(f.mod, f.name) === getglobal(Base, f.name) ? f.name : f
    args = Any[ex.head === :call && i == 1 ? callee(a) : _support_canonical(a, definitions, seen)
        for (i, a) in enumerate(ex.args) if !(a isa LineNumberNode)]
    if ex.head === :call && length(args) == 3 && _symbol_in(args[1], (:max, :min))
        a, b = args[2], args[3]
        a isa Real && b isa Real && return args[1] === :max ? max(a, b) : min(a, b)
        return Expr(:call, args[1], sort!(Any[a, b]; by = repr)...)
    end
    return Expr(ex.head, args...)
end

function _validate_factors(plan::StructuralPlan)
    definitions = Set{Symbol}(a.name for a in _definitions(plan))
    names = Symbol[f.name for f in plan.factors]
    length(unique(names)) == length(names) || _fail(:factor,
        "a deterministic value may have only one density factor")
    for f in plan.factors
        f.name in definitions || _fail(f.label,
            "a deterministic density factor needs an assignment for $(f.name)")
        f isa ArrayParameter && _validate_vector_factor(plan, f)
    end
    scalar_definitions = Set(a.name for a in plan.assignments)
    for name in plan.cell_priors
        name in scalar_definitions || _fail(name,
            "a cell prior must name a scalar graph assignment")
    end
    arrays = Set(p.name for p in plan.array_parameters)
    for (site, (name, dims)) in plan.cell_latents
        site in arrays || _fail(name,
            "a dotted cell latent's coordinates must be an array parameter")
        (dims in _defined_names(plan) || haskey(plan.columns, dims)) || _fail(name,
            "a dotted cell latent's dimensions must be a definition")
    end
    for (site, g) in plan.cell_geometries
        site in arrays || _fail(g.name,
            "a joint cell latent's coordinates must be an array parameter")
        for d in (g.shapes, g.offsets)
            (d in _defined_names(plan) || haskey(plan.columns, d)) || _fail(g.name,
                "a joint cell latent's shapes and offsets must be definitions")
        end
        g.logjac in scalar_definitions || _fail(g.name,
            "a joint cell latent's log-Jacobian must be a scalar graph assignment")
    end
    return nothing
end

# Uniform priors carry their own interval support: bounds are finite
# literals in order. Sampled or per-cell bounds are rejected — static
# layout cannot transform parameter-dependent support (SB allows sampled
# Uniform endpoints; the thin layer fails closed on them).
function _validate_uniform_args(label, family::Symbol, args::NamedTuple)
    family === :uniform || return nothing
    lo, hi = args.arg1, args.arg2
    all(x -> x isa Symbol || (x isa Real && isfinite(x)), (lo, hi)) ||
        _fail(label, "uniform bounds must be finite values or declared names")
    if lo isa Real && hi isa Real
        lo < hi || _fail(label, "uniform needs lower < upper, got ($lo, $hi)")
    end
    return nothing
end

# Shared support-override rule for scalar and per-cell latent parameters:
# `:positive` half-truncates a symmetric real-support family, and the
# +log(2) renormalization is exact only for a literal zero location.
# `(:interval, lo, hi)` is a two-sided finite truncation with finite lo < hi;
# the family must be real-support (a truncated Normal), and the density carries
# the exact -log(cdf(hi) - cdf(lo)) renormalization at any location.
# `(:upper, hi)` is an upper-only truncation with a finite hi; the family must
# be real-support (a truncated Normal), and the density is Stan's upper-bound
# transform with its normalized upper-tail density.
function _validate_support_override(label, family::Symbol,
        ov::SupportOverride, args::NamedTuple)
    ov === nothing && return nothing
    # Continuous interval mass uses F(hi)-F(lo). Integer truncation includes
    # the lower lattice point and needs F(floor(hi))-F(ceil(lo)-1); do not
    # silently apply the continuous normalizer to the new integer families.
    if get(SAMPLED_SUPPORT, family, nothing) === :integer &&
            !(ov isa Tuple && ov[1] === :restricted)
        _fail(label, "normalized truncation of an integer parameter is not implemented yet")
    end
    if _has_interval_bounds(ov)
        ov[1] === :truncated && family === :flat &&
            _fail(label, "truncation requires a proper univariate distribution")
        if ov[1] === :restricted_half
            family in (:normal, :cauchy) && args.arg1 == 0 ||
                _fail(label, "restricted half support requires a zero-location Normal or Cauchy")
        end
        length(ov) == 3 || _fail(label, "truncated support takes (lo, hi)")
        for x in ov[2:end]
            x isa Symbol || x isa Expr || (x isa Real && !isnan(x)) ||
                _fail(label, "truncation bounds must be values or declared names")
        end
        if ov[2] isa Real && ov[3] isa Real
            valid = get(SAMPLED_SUPPORT, family, nothing) === :integer ?
                ov[2] <= ov[3] : ov[2] < ov[3]
            valid || _fail(label, "truncation bounds are out of order")
        end
        return nothing
    end
    family === :uniform && _fail(label,
        "a uniform prior carries its own interval support — no support " *
        "override applies, got $ov")
    if ov isa Tuple
        if ov[1] === :lower
            length(ov) == 2 || _fail(label,
                "tuple support override must be (:lower, lo), got $ov")
            family === :lognormal || _fail(label,
                "a :lower override is a lower-truncated LogNormal " *
                "(`truncated(LogNormal(m, s), lo, Inf)`); got $family")
            lo = ov[2]
            lo isa Symbol || (isfinite(lo) && lo >= 0) || _fail(label,
                ":lower bound must be a finite non-negative literal or a " *
                "data name; got $lo")
            return nothing
        end
        if ov[1] === :upper
            length(ov) == 2 || _fail(label,
                "tuple support override must be (:upper, hi), got $ov")
            (family === :normal || family === :flat) || _fail(label,
                "an :upper override is a truncated Normal or an " *
                "upper-bounded flat in slice 1 " *
                "(`truncated(Normal(mu, s), -Inf, hi)` / " *
                "`Flat()` with a hand-built upper support); got $family")
            hi = ov[2]
            isfinite(hi) || _fail(label,
                ":upper bound must be finite; got $hi")
            return nothing
        end
        head = ov[1]
        (head === :interval &&
            length(ov) == 3) || _fail(label,
            "tuple support override must be (:interval, lo, hi), " *
            "or (:upper, hi); got $ov")
        (family === :normal || family === :flat) || _fail(label,
            "an $head override is a truncated Normal or a " *
            "flat-on-an-interval in slice 1 " *
            "(`truncated(Normal(mu, s), lo, hi)` / " *
            "`Uniform(lo, hi)`); got $family")
        lo, hi = ov[2], ov[3]
        (isfinite(lo) && isfinite(hi)) || _fail(label,
            "$head bounds must be finite (a one-sided or half truncation " *
            "uses :positive); got ($lo, $hi)")
        lo < hi || _fail(label,
            "$head lower bound must be < upper bound; got ($lo, $hi)")
        return nothing
    end
    ov === :positive ||
        _fail(label, "support override must be :positive; use HalfNormal(s), HalfCauchy(s) or truncated(D, lo, hi), got $ov")
    family === :flat && _fail(label,
        "Flat() is an improper real prior; use Exponential(s) or Uniform(lo, hi) for explicit support")
    family in SYMMETRIC_SAMPLED_FAMILIES || _fail(label,
        "$ov override only applies to symmetric real-support families " *
        "($(join(SYMMETRIC_SAMPLED_FAMILIES, ", "))); got $family")
    loc = family === :student_t ? values(args)[2] : first(values(args))
    loc isa Real && loc == 0 || _fail(label,
        "$ov override requires literal zero location " *
        "(the half shape truncates at 0); got $(repr(loc))")
    return nothing
end

# Per-cell latent (plate) parameters: same family/arity/support grammar as
# scalar SampledParameters. Prior args are either SHARED across cells (a
# literal or a scalar parameter/assignment name) or PER-CELL (a derived column,
# giving a varying prior mean/scale — the varying-intercept shape); never
# another latent vector. The range declares its own domain; `nothing`
# infers a consuming response's axis at binding.
function _validate_plate_parameters(plan::StructuralPlan)
    for p in plan.plate_parameters
        if p.family === :external
            _validate_external_parameter(plan, p)
            if p.name ∉ plan.conditioned
                p.args.geometry.shape == () || _fail(p.label, "plate geometry must be scalar")
                p.args.geometry.unconstrained == 1 || _fail(p.label,
                    "a scalar plate cell needs one packed coordinate; declare an array for joint geometry")
            end
            continue
        end
        haskey(SAMPLED_ARITY, p.family) || _fail(p.label,
            "plate family $(p.family) not in the slice-1 set " *
            "($(join(sort!(collect(keys(SAMPLED_ARITY))), ", ")))")
        arity = SAMPLED_ARITY[p.family]
        expected_keys = ntuple(i -> Symbol(:arg, i), arity)
        Tuple(keys(p.args)) === expected_keys || _fail(p.label,
            "family $(p.family) takes positional keys $expected_keys, " *
            "got $(Tuple(keys(p.args)))")
        for (k, v) in pairs(p.args)
            v isa Number && continue
            v isa Symbol || _fail(p.label,
                "arg $k must be a literal, a scalar parameter/assignment name, " *
                "or a per-cell column (data or derived)")
            _is_plate_param(plan, v) && _fail(p.label,
                "arg $k is the latent vector $v — a per-cell latent's prior args " *
                "are shared scalars or per-cell columns, never another latent")
            # scalar (shared) and derived (per-cell) resolve structurally; a raw
            # data-column arg (per-cell) resolves at bind, like any data ref.
        end
        _validate_uniform_args(p.label, p.family, p.args)
        _validate_support_override(p.label, p.family, p.support_override, p.args)
        if p.range isa UnitRange
            r = p.range
            first(r) == 1 || _fail(p.label,
                "plate range must start at 1 (`1:N`), got $(first(r)):$(last(r))")
        elseif p.range isa Expr
            r = p.range
            valid = (Meta.isexpr(r, :call, 2) && r.args[1] === :eachindex && r.args[2] isa Symbol) ||
                (Meta.isexpr(r, :call, 3) && r.args[1] === :axes && r.args[2] isa Symbol &&
                    r.args[3] isa Int && r.args[3] >= 1) ||
                (_plate_count_range(r) && r.args[2] === 1)
            valid || _fail(p.label, "plate iterator must be 1:N, eachindex(v) or axes(v, d)")
        end
    end
    return nothing
end

# Leveled-family predicates (response/trials/link rules are per group).
_is_ordered_family(f) = f === OrderedLogisticFam || f === OrdinalFam
_is_simplex_family(f) = f === MultinomialFam || f === CategoricalFam
_is_leveled_family(f) = f === CategoricalLogitFam || _is_ordered_family(f) ||
    _is_simplex_family(f)

# Graph-law keywords are shared by Julia broadcast unless an authored outer
# index explicitly made them row arguments. This projection is used only for
# aligned-read analysis; the original RHS retains every dependency.
_mixture_row_arguments(args) = Expr(:tuple, _external_arguments(args)...,
    (keyword.args[end] for (index, keyword) in enumerate(_external_keywords(args))
        if index in get(args, :keyword_rows, ()))...)
_mixture_shared_keywords(r::LikelihoodSpec) = Any[keyword.args[end]
    for component in r.mixture_components
    for (index, keyword) in enumerate(_external_keywords(component.args))
    if index ∉ get(component.args, :keyword_rows, ())]

# The fields a response's observations read entry by entry. A mixture reads
# its component slots; its predictor is only an anchor and can name a shared
# weight vector with an independent axis. Component RHSs here are dependency
# projections, never executable law expressions.
_observation_fields(r::LikelihoodSpec) =
    r.family === MixtureFam ? _with(r; predictor = r.response,
        mixture_components = NamedTuple[merge(component, (; args = merge(component.args,
            (; rhs = _mixture_row_arguments(component.args))))) for component in r.mixture_components],
        mixture_weights = r.mixture_weights isa MixtureWeightRows ? r.mixture_weights : nothing) :
    _is_ordered_family(r.family) && r.thresholds isa Symbol ?
        _with(r; thresholds = nothing) : r

# Whether `nm` names a value of `plan` a response reads whole: a sampled or
# declared parameter, a definition, or bound data. An unbound plan does not
# know its data names; binding checks them.
function _plan_value_name(plan, nm::Symbol)
    named(xs) = any(x -> x.name === nm, xs)
    return named(plan.parameters) || named(plan.vector_parameters) ||
        named(plan.array_parameters) || named(plan.plate_parameters) ||
        named(plan.assignments) || named(plan.derived) ||
        any(s -> nm in s.states, plan.scans) ||
        any(p -> first(p) === nm, plan.named_values) ||
        haskey(plan.columns, nm) || isempty(plan.columns)
end

# Ordered vectors use the same scalar element densities as ordinary
# priors, with the ordering transform independent of the chosen family.
# A `Flat()` element has zero density, so `c ~ Ordered(Flat(), n)` is
# Stan's `ordered[n] c;` with no prior statement: the transform Jacobian.
const _VECTOR_ELEMENT_FAMILIES = Dict{Symbol,Symbol}(
    :ordered_normal => :normal, :vector_normal => :normal,
    :ordered_cauchy => :cauchy, :ordered_laplace => :laplace,
    :ordered_logistic => :logistic, :ordered_student_t => :student_t,
    :ordered_flat => :flat,
    :vector_cauchy => :cauchy, :vector_laplace => :laplace,
    :vector_logistic => :logistic, :vector_student_t => :student_t,
    :vector_flat => :flat,
)
_is_ordered_parameter(f) = haskey(_VECTOR_ELEMENT_FAMILIES, f) &&
    startswith(String(f), "ordered_")

"""Vector-parameter families and their positional arg keys."""
const VECTOR_ARITY = Dict{Symbol,Tuple{Vararg{Symbol}}}(
    :ordered_normal => (:arg1, :arg2),
    :ordered_cauchy => (:arg1, :arg2),
    :ordered_laplace => (:arg1, :arg2),
    :ordered_logistic => (:arg1, :arg2),
    :ordered_student_t => (:arg1, :arg2, :arg3),
    :ordered_flat => (),
    :vector_normal => (:arg1, :arg2),
    :vector_cauchy => (:arg1, :arg2),
    :vector_laplace => (:arg1, :arg2),
    :vector_logistic => (:arg1, :arg2),
    :vector_student_t => (:arg1, :arg2, :arg3),
    :vector_flat => (),
    :simplex_dirichlet => (:arg1,),
    :positive_exponential => (:arg1,),
    :cholesky_corr_lkj => (:arg1,),
)

"""Joint-factor vector families (the correlated-outcomes factor pieces)."""
const _JOINT_FACTOR_FAMILIES = (:positive_exponential, :cholesky_corr_lkj)

# Constrained vector (cutpoint/threshold/simplex) parameters: family/arity
# plus ordinary value arguments. Sizes resolve at bind (`nothing` = infer from the linked leveled
# response or an explicit value shape); an explicit size is bounds-checked here and linked-checked in
# `_validate_responses`. Vector declarations can have several readers.
function _validate_vector_parameters(plan::StructuralPlan)
    for p in plan.vector_parameters
        p.size isa Union{Symbol,Expr} && !haskey(_VECTOR_ELEMENT_FAMILIES, p.family) &&
            _fail(p.label, "family $(p.family) needs a concrete integer size")
        haskey(VECTOR_ARITY, p.family) || _fail(p.label,
            "vector family $(p.family) unknown (admitted: ordered_normal, " *
            "vector_normal, simplex_dirichlet, positive_exponential, " *
            "cholesky_corr_lkj)")
        expected = VECTOR_ARITY[p.family]
        Tuple(keys(p.args)) === expected || _fail(p.label,
            "family $(p.family) takes positional keys $expected, got " *
            "$(Tuple(keys(p.args)))")
        if p.family === :simplex_dirichlet
            alpha = p.args.arg1
            if alpha isa AbstractVector
                isempty(alpha) && _fail(p.label, "Dirichlet concentration vector must be nonempty")
                all(x -> x isa Real && isfinite(x) && x > 0, alpha) || _fail(
                    p.label, "Dirichlet concentrations must be finite and strictly positive")
                p.size === nothing || p.size == length(alpha) || _fail(p.label,
                    "simplex size $(p.size) disagrees with its concentration length $(length(alpha))")
            elseif alpha isa Symbol || alpha isa Expr
                for ref in _value_symbols(alpha)
                    (!isbound(plan) || ref in _all_name_set(plan) || haskey(plan.columns, ref)) ||
                        _fail(p.label, "Dirichlet concentration references unknown name $ref")
                end
            else
                _fail(p.label, "Dirichlet concentration must be a vector value")
            end
            p.size === nothing || p.size >= 1 || _fail(p.label,
                "simplex size must be ≥ 1, got $(p.size)")
        elseif p.family === :positive_exponential
            th = p.args.arg1
            if th isa Symbol
                th in _union_name_set(plan) || _fail(p.label,
                    "exponential scale $th is not a scalar " *
                    "parameter/assignment name")
            else
                (th isa Real && isfinite(th) && th > 0) || _fail(p.label,
                    "exponential scale must be a finite positive literal " *
                    "or a scalar parameter/assignment name, got $(repr(th))")
            end
            p.size !== nothing || _fail(p.label,
                "joint-factor scales need a concrete size (the joint width " *
                "K — sizes are structural, never inferred)")
            p.size >= 1 || _fail(p.label,
                "joint-factor scales size must be ≥ 1, got $(p.size)")
        elseif p.family === :cholesky_corr_lkj
            eta = p.args.arg1
            (eta isa Real && isfinite(eta) && eta > 0) || _fail(p.label,
                "LKJ shape must be a finite positive literal " *
                "(a hyperparameter), got $(repr(eta))")
            p.size !== nothing || _fail(p.label,
                "joint-factor LKJ Cholesky needs a concrete size (the joint " *
                "width K — sizes are structural, never inferred)")
            p.size >= 1 || _fail(p.label,
                "joint-factor LKJ Cholesky size must be ≥ 1, got $(p.size)")
        else
            for (key, arg) in pairs(p.args)
                if arg isa Symbol
                    (!isbound(plan) || arg in _all_name_set(plan) ||
                        haskey(plan.columns, arg)) || _fail(p.label,
                            "element prior $key references unknown name $arg")
                else
                    (arg isa Real && isfinite(arg)) || _fail(p.label,
                        "element prior $key must be finite, got $(repr(arg))")
                end
            end
            # `Flat()` elements take no arguments, so there is no scale.
            element = _VECTOR_ELEMENT_FAMILIES[p.family]
            scale = get(p.args, element === :student_t ? :arg3 : :arg2, nothing)
            scale isa Real && scale <= 0 && _fail(p.label,
                "element prior scale must be positive")
            if element === :student_t
                nu = p.args.arg1
                nu isa Real && nu <= 0 && _fail(p.label,
                    "element prior degrees of freedom must be positive")
            end
            p.size === nothing || p.size isa Union{Symbol,Expr} || p.size >= 0 || _fail(p.label,
                "threshold size must be ≥ 0, got $(p.size)")
        end
    end
    # Linkage: a vector parameter may be referenced by several responses
    # (as `thresholds` for ordered families, as `threshold_coefs` for
    # per-threshold Ordinal, as the simplex `predictor`, or as a joint
    # factor piece).
    refs = Dict{Symbol,Vector{Symbol}}(
        p.name => Symbol[] for p in plan.vector_parameters)
    for r in plan.responses
        if r.thresholds !== nothing
            if haskey(refs, r.thresholds)
                push!(refs[r.thresholds], r.label)
            else
                name = _threshold_name(r.thresholds)
                _reads_data_only(plan, name, _all_name_set(plan), Set{Symbol}()) ||
                    any(a -> a.name === name, plan.assignments) ||
                    _is_derived(plan, name) || _fail(r.label,
                    "thresholds $name must be a vector parameter, data or " *
                    "a vector the model computes")
            end
        end
        if r.threshold_coefs !== nothing
            haskey(refs, r.threshold_coefs) || _fail(r.label,
                "threshold_coefs parameter $(r.threshold_coefs) is not a " *
                "vector parameter")
            push!(refs[r.threshold_coefs], r.label)
        end
        if _is_simplex_family(r.family) && haskey(refs, r.predictor)
            push!(refs[r.predictor], r.label)
        end
        # A joint response links its factor's two pieces explicitly (existence
        # + family diagnosis belongs to `_validate_joint_response`, which runs
        # later with the full response context — here only count the edges).
        if r.family === MvNormalCholeskyFam
            for f in (r.factor_scales, r.factor_corr)
                f === nothing && continue
                haskey(refs, f) && push!(refs[f], r.label)
            end
        end
        # A mixture response links its weights simplex the same way (a
        # literal-weights mixture links nothing).
        if r.family === MixtureFam && r.mixture_weights isa Symbol
            haskey(refs, r.mixture_weights) &&
                push!(refs[r.mixture_weights], r.label)
        end
    end
    # Every declaration contributes its prior, including an otherwise
    # unused latent. Its extent must resolve from the declaration at bind.
    return nothing
end

"""Canonical in-graph node names: reserved across every plan namespace."""
const RESERVED_NODES = (:prior, :likelihood, :log_jacobian, :posterior, :pointwise, :unconstrained)

"""
    topological_order(plan) -> Vector{Symbol}

Evaluation order over parameters ∪ assignments ∪ derived columns (Kahn's
algorithm). Among names whose dependencies are met, the earliest declared
comes first, so the same plan always gives the same order. Loud on cycles
(and, on bound plans, unknown references — unbound plans defer name
resolution to bind). Shared by validation and the generator.
"""
function topological_order(plan::StructuralPlan)
    names = _union_names(plan)
    allnames = _all_names(plan)
    deps = Dict{Symbol,Set{Symbol}}()
    # Names in declaration order: the order of the plan's tables, each name
    # at its first entry.
    declared = Symbol[]
    function depend!(name, refs)
        haskey(deps, name) || push!(declared, name)
        deps[name] = refs
    end
    for s in plan.scans
        refs = Set{Symbol}()
        locals = Set(st.target for st in s.step if !st.indexed)
        for st in (s.setup..., s.step...), expr in _scan_reads(st)
            union!(refs, _expr_value_symbols(expr))
        end
        filter!(r -> r in allnames && r ∉ s.states && r ∉ locals, refs)
        for state in s.states
            depend!(state, copy(refs))
        end
    end
    for p in plan.parameters
        refs = Set{Symbol}()
        for v in (values(p.args)..., _support_args(p.support_override)...)
            for ref in _value_symbols(v)
                categorical_value = p.family === :categorical &&
                    (ref in allnames || !isbound(plan) || haskey(plan.columns, ref))
                (ref in names || categorical_value || p.family === :external || (p.family === :binomial && p.name in plan.conditioned &&
                    (!isbound(plan) || haskey(plan.columns,ref)))) ||
                    _fail(p.label, "bound or arg references unknown name $ref")
                (ref in names || (p.family === :categorical && ref in allnames)) &&
                    push!(refs, ref)
            end
        end
        depend!(p.name, refs)
    end
    # Vector parameters are constrained in the layout transforms, ahead of
    # every definition that reads them (functions as values).
    for v in _vector_value_names(plan)
        haskey(deps, v) || depend!(v, Set{Symbol}())
    end
    for p in plan.vector_parameters
        p.family === :simplex_dirichlet || continue
        depend!(p.name, Set(ref for ref in _value_symbols(p.args.arg1)
            if ref in allnames))
    end
    # Per-cell latent (plate) parameters: prior args are shared scalars,
    # per-cell derived columns, or raw data columns (never another latent).
    # They constrain in the layout transforms like scalar params; a
    # param/assignment/derived arg must be computed before the prior, so it is
    # a real dependency edge. A raw data-column arg is always available (not a
    # node) and is validated at bind, so it adds no edge here.
    for p in plan.plate_parameters
        refs = Set{Symbol}()
        for v in (values(p.args)..., _support_args(p.support_override)...)
            v isa Symbol || continue
            v in allnames && push!(refs, v)
        end
        depend!(p.name, refs)
    end
    # Declared array parameters constrain in the layout transforms; a
    # name their prior arguments read is a dependency (expressions
    # included).
    for p in plan.array_parameters
        refs = Set{Symbol}()
        for v in (values(p.args)..., _support_args(p.support_override)...)
            (v isa Symbol || v isa Expr) || continue
            for r in _symbols_in(v)
                r in allnames && push!(refs, r)
            end
        end
        depend!(p.name, refs)
    end
    for a in plan.assignments
        refs = Symbol[]
        _collect_assignment_refs!(refs, a.expr, plan, a.label, isbound(plan))
        if isbound(plan)
            for r in refs
                r in allnames || _fail(a.label, "assignment references unknown name $r")
            end
        end
        depend!(a.name, Set{Symbol}(r for r in refs if r in allnames))
    end
    for d in plan.derived
        refs = Symbol[]
        if d.expr isa Symbol
            _validate_vector_alias(d, plan, isbound(plan))
            d.expr in allnames && push!(refs, d.expr)
        else
            _collect_vector_refs!(refs, d.expr, plan, d.label, isbound(plan))
        end
        if isbound(plan)
            for r in refs
                r in allnames || _fail(d.label, "derived column references unknown name $r")
            end
        end
        depend!(d.name, Set{Symbol}(r for r in refs if r in allnames))
    end
    # Take ready names by declaration rank, never by Dict/Set iteration:
    # that orders independent names by their hashes, and a gensym name (a
    # private producer hoisted out of a cell, such as a selected observation
    # argument) hashes differently in every lowering, so one source would
    # generate programs whose statements differ in order.
    rank = Dict{Symbol,Int}(name => i for (i, name) in enumerate(declared))
    remaining = Dict{Symbol,Int}(name => length(d) for (name, d) in deps)
    dependents = Dict{Symbol,Vector{Symbol}}(name => Symbol[] for name in declared)
    for name in declared, d in deps[name]
        push!(dependents[d], name)
    end
    order = Symbol[]
    # Ready ranks, latest first, so `pop!` takes the earliest declared.
    ready = Int[rank[name] for name in Iterators.reverse(declared)
        if remaining[name] == 0]
    while !isempty(ready)
        name = declared[pop!(ready)]
        push!(order, name)
        for m in dependents[name]
            remaining[m] -= 1
            remaining[m] == 0 || continue
            r = rank[m]
            insert!(ready, searchsortedfirst(ready, r; rev = true), r)
        end
    end
    cyclic = sort!([name for (name, n) in remaining if n > 0])
    isempty(cyclic) ||
        _fail(:plan, "cyclic parameter/assignment dependency: $(join(cyclic, ", "))")
    return order
end

function _validate_topo_order(plan::StructuralPlan)
    topological_order(plan)
    return nothing
end

function _validate_matrices(plan::StructuralPlan)
    matnames = Set{Symbol}(m.name for m in plan.matrices)
    # One coefficient per column binds term matrices only: a value matrix
    # is plain data (`hcat(x, x)` is a valid matrix).
    values = _value_design_matrix_names(plan)
    for m in plan.matrices
        isempty(m.columns) && _fail(m.label,
            "design matrix $(m.name) has no columns " *
            "(hcat needs at least one)")
        seen_cols = Set{Symbol}()
        n_intercept = 0
        for c in m.columns
            if c === nothing
                n_intercept += 1
                n_intercept > 1 && m.name ∉ values && _fail(m.label,
                    "design matrix $(m.name) has two intercept positions " *
                    "— one coefficient per column")
                continue
            end
            c in seen_cols && m.name ∉ values && _fail(m.label,
                "design matrix $(m.name) repeats column $c " *
                "— one coefficient per column")
            push!(seen_cols, c)
            c in matnames && _fail(m.label,
                "design matrix $(m.name) nests matrix $c — nested hcat " *
                "is not in slice D1 (flatten it)")
            _is_plate_param(plan, c) && _fail(m.label,
                "design matrix $(m.name) over the latent vector $c is not " *
                "in slice D1 (the me mirror stays affine)")
            any(s -> c in s.states, plan.scans) && _fail(m.label,
                "design matrix $(m.name) over scan state $c is not in " *
                "slice D1 (data/derived columns only)")
            any(p -> p.name === c, plan.parameters) && _fail(m.label,
                "design matrix $(m.name) over sampled parameter $c is not " *
                "in slice D1 (data/derived columns only)")
            any(p -> p.name === c, plan.vector_parameters) && _fail(m.label,
                "design matrix $(m.name) over vector parameter $c is not " *
                "in slice D1 (data/derived columns only)")
            any(a -> a.name === c, plan.assignments) && _fail(m.label,
                "design matrix $(m.name) over scalar assignment $c is not " *
                "in slice D1 (data/derived columns only)")
        end
    end
    return nothing
end

function _validate_predictors(plan::StructuralPlan)
    for pred in plan.predictors
        isempty(pred.terms) &&
            _fail(pred.label, "predictor $(pred.name) has no terms (empty design)")
        for t in pred.terms
            _validate_term(t, pred, plan)
        end
    end
    return nothing
end

function _validate_term(t::TermSpec, pred::PredictorSpec, plan::StructuralPlan)
    if _parameter_term(t)
        _validate_parameter_term(t, plan)
        t = TermSpec(t.kind, t.columns,
            _term_structure_options(t),
            t.addressee, t.label)
    end
    if t.kind === ScanSummandTerm
        _validate_scan_term(t, pred, plan)
        return nothing
    end
    if t.kind === MatrixTerm
        _validate_matrix_term(t, pred, plan)
        return nothing
    end
    if t.kind === ComposedTerm
        _validate_composed_term(t, pred, plan)
        return nothing
    end
    t.options == NamedTuple() ||
        _fail(t.label, "terms take no options (slice 1: factor sizing " *
                       "lives in LevelMap)")
    if t.kind === FactorTerm
        length(t.columns) == 1 ||
            _fail(t.label, "factor term takes exactly one grouping column")
        for c in t.columns
            _is_derived(plan, c) && _fail(t.label,
                "factor over the derived column $c needs pre-evaluation " *
                "level knowledge — factors take raw grouping columns in slice 1")
        end
    elseif t.kind === LatentTerm
        length(t.columns) == 1 ||
            _fail(t.label, "latent term takes exactly one latent-vector name")
        c = only(t.columns)
        (_is_plate_param(plan, c) || _is_derived(plan, c)) || _fail(t.label,
            "latent term over $c needs a per-cell latent parameter " *
            "(a `PlateParameter`) or a derived column that transforms one")
    else
        if t.kind === ContinuousTerm || t.kind === OffsetTerm
            length(t.columns) == 1 ||
                _fail(t.label, "term takes exactly one column")
        elseif t.kind === InterceptTerm
            isempty(t.columns) ||
                _fail(t.label, "intercept term takes no columns")
        end
    end
    return nothing
end

function _validate_parameter_term(t::TermSpec, plan::StructuralPlan)
    name = t.options.parameter
    name isa Symbol || _fail(t.label, "affine parameter must be a name")
    (hasproperty(t.options, :sign) && t.options.sign in (-1, 1)) || _fail(t.label,
        "affine parameter sign must be -1 or 1")
    if t.kind in (FactorTerm, MatrixTerm)
        any(p -> p.name === name, plan.array_parameters) || _fail(t.label,
            "affine term reads unknown array parameter $name")
    else
        any(p -> p.name === name, plan.parameters) || _fail(t.label,
            "affine term reads unknown scalar parameter $name")
    end
    return nothing
end

# A matrix term names its design matrix in `options` (`(matrix,)` — the
# gather options precedent) and carries exactly the matrix's data
# columns in order (intercept positions excluded — they take no column);
# its addressee is the matrix name. Per-element prior coverage (one
# PopulationPrior row per element addressee) is checked in
# `_validate_priors`, which expands the matrix.
function _validate_matrix_term(t::TermSpec, pred::PredictorSpec, plan::StructuralPlan)
    o = t.options
    Tuple(keys(o)) === (:matrix,) ||
        _fail(t.label, "matrix term options must be exactly " *
              "`(matrix,)`, got $(Tuple(keys(o)))")
    o.matrix isa Symbol ||
        _fail(t.label, "matrix term matrix must be a Symbol, " *
              "got $(repr(o.matrix))")
    m = _find_matrix(plan, o.matrix)
    m === nothing &&
        _fail(t.label, "matrix term addresses unknown design matrix " *
              ":$(o.matrix)")
    data_cols = Symbol[c for c in m.columns if c !== nothing]
    t.columns == data_cols ||
        _fail(t.label, "matrix term columns must be exactly the " *
              "design-matrix data columns in order ($(data_cols)), " *
              "got $(t.columns)")
    t.addressee === o.matrix ||
        _fail(t.label, "matrix term addressee must be its matrix " *
              ":$(o.matrix), got $(t.addressee)")
    return nothing
end

function _validate_scan_term(t::TermSpec, pred::PredictorSpec, plan::StructuralPlan)
    o = t.options
    Tuple(keys(o)) === (:scan_id, :coef) ||
        _fail(t.label, "scan summand options must be exactly " *
              "`(scan_id, coef)`, got $(Tuple(keys(o)))")
    o.scan_id isa Symbol ||
        _fail(t.label, "scan summand scan_id must be a Symbol, " *
              "got $(repr(o.scan_id))")
    (o.coef === nothing || o.coef isa Symbol) ||
        _fail(t.label, "scan summand coef must be a Symbol or nothing " *
              "(a beta-free splice), got $(repr(o.coef))")
    isempty(t.columns) ||
        _fail(t.label, "scan summand carries no columns (the state is " *
              "sampled, not data), got $(t.columns)")
    t.addressee === t.label ||
        _fail(t.label, "scan summand addressee must be its own label " *
              "(self-addressed, no population prior), got $(t.addressee)")
    any(s -> _symbol_in(o.scan_id, s.states), plan.scans) ||
        _fail(t.label, "scan summand addresses unknown scan state " *
              ":$(o.scan_id) (no such `@scan` carried array)")
    o.coef === nothing && return nothing
    _symbol_in(o.coef, _union_name_set(plan)) ||
        _fail(t.label, "scan summand coef :$(o.coef) must name a scalar " *
              "parameter or assignment")
    return nothing
end

const _COMPOSED_OPS = (:.*, :.+, :.-)
# Elementwise unary maps admitted over a composed subtree (`exp.(la)` —
# the IRT discrimination `a = exp(log_a)`; `logistic.(xi)` — sigmoid
# transient/saturating curves), spelled as Julia dotted calls. At a
# location, one of these over ONE bare sub-predictor is a link spelling.
const _COMPOSED_UNARY = (:exp, :logistic, :normcdf, :cexpexp)
# The other dotted operators (`mu ./ s`, `mu .^ 2`, comparisons for
# `ifelse.`): plain broadcast math over the LP nodes.
const _COMPOSED_MORE_OPS = Tuple(op for op in ELEMENTWISE_OPS
    if op ∉ _COMPOSED_OPS)
# Every elementwise map a composed tree admits: the link-shaped unary
# maps, the dotted built-in math functions, `ifelse.`, and any dotted
# function visible in the model module (a `GlobalRef` head after
# resolution — functions as values: `hypot.(s1, mu .* s2)`).
_composed_map_fn(f) = f isa GlobalRef || f === :ifelse ||
    _symbol_in(f, _COMPOSED_UNARY) || _symbol_in(f, ELEMENTWISE_FNS)
# A data design-matrix product is affine in its coefficient vector, just
# as its equivalent sum of intercept and continuous terms is.
const _COMPOSED_AFFINE_KINDS =
    (InterceptTerm, ContinuousTerm, FactorTerm, OffsetTerm, MatrixTerm)
# Sub-predictors are affine.
const _COMPOSED_SUB_KINDS = _COMPOSED_AFFINE_KINDS

"""Recurse a composed tree: leaves must be declared subs/scalars/data
columns (a literal arrives as a named scalar leaf), nodes dotted
operators of matching arity or admitted elementwise maps
(`_composed_map_fn`). Returns the leaf set."""
function _validate_composed_tree(tree, subs::Vector{Symbol},
        scalars::Vector{Symbol}, label::Symbol,
        datas::Vector{Symbol} = Symbol[])
    allowed = union(subs, scalars, datas)
    leaves = Symbol[]
    if _is_plate_column_expr(tree)
        # The lambda owns its cell locals; the plate inputs and the values
        # the cell closes over reference model values. Its body remains the
        # ordinary retained RK cell.
        names = Symbol[]
        for input in tree.args[1].args[2:end]
            append!(names, _expr_value_symbols(input))
        end
        append!(names, sort!(collect(_plate_column_captures(tree))))
        for name in names
            name in allowed || _fail(label,
                "composed plate input $name is not a declared value")
            push!(leaves, name)
        end
        return leaves
    end
    function walk(node)
        if node isa Symbol
            node in allowed || _fail(label,
                "composed tree leaf $node is neither a declared " *
                "sub-predictor $subs, a scalar $scalars, nor a data " *
                "column $datas")
            push!(leaves, node)
            return nothing
        end
        if node isa Expr && node.head === :. && length(node.args) == 2
            f, tup = node.args
            _composed_map_fn(f) || _fail(label,
                "composed tree map $(repr(f)). is not admitted (" *
                "$(join(string.(_COMPOSED_UNARY, "."), ", ")), the dotted " *
                "built-in math functions, `ifelse.`, or a module function)")
            Meta.isexpr(tup, :tuple) && !isempty(tup.args) || _fail(label,
                "composed tree map $f. takes operands, got $(repr(node))")
            f isa Symbol && length(tup.args) != _elementwise_arity(f) &&
                _fail(label, "composed tree map $f. takes " *
                    "$(_operands_phrase(_elementwise_arity(f))), got " *
                    "$(repr(node))")
            foreach(walk, tup.args)
            return nothing
        end
        node isa Expr && node.head === :call && !isempty(node.args) &&
            node.args[1] isa Symbol || _fail(label,
                "composed tree node $(repr(node)) is not a dotted call " *
                "(dotted operators and maps over sub-predictors and scalars)")
        op = node.args[1]
        op in _COMPOSED_OPS || op in _COMPOSED_MORE_OPS || _fail(label,
            "composed tree op $op is not admitted (dotted operators only)")
        args = node.args[2:end]
        if op === :.-
            length(args) == 1 || length(args) == 2 ||
                _fail(label, "composed `.−` takes one or two operands, " *
                      "got $(length(args))")
        else
            length(args) == 2 ||
                _fail(label, "composed `$op` takes two operands, " *
                      "got $(length(args))")
        end
        for a in args
            walk(a)
        end
        return nothing
    end
    walk(tree)
    return leaves
end

function _validate_composed_term(t::TermSpec, pred::PredictorSpec,
        plan::StructuralPlan)
    o = t.options
    Tuple(keys(o)) === (:tree, :subs, :scalars) ||
        _fail(t.label, "composed options must be exactly " *
              "`(tree, subs, scalars)`, got $(Tuple(keys(o)))")
    o.subs isa Vector{Symbol} && o.scalars isa Vector{Symbol} ||
        _fail(t.label, "composed subs/scalars must be `Vector{Symbol}`")
    # Columns are exactly the tree's data leaves (bound data read
    # elementwise in-graph, e.g. `(log_time .- loc) .* exp.(ls)`).
    datas = Symbol[c for c in t.columns]
    for c in datas
        c in o.subs || c in o.scalars || continue
        _fail(t.label, "composed column $c collides with a sub-predictor " *
              "or scalar name")
    end
    isempty(o.subs) || length(pred.terms) == 1 ||
        _fail(t.label, "composed term is the whole linear predictor " *
              "(no sibling design terms in v1)")
    !isempty(o.subs) && any(pp -> pp.predictor === pred.name, plan.population_priors) &&
        _fail(t.label, "composed predictor $(pred.name) takes no " *
              "population priors (coefficients live in the " *
              "sub-predictors)")
    myidx = findfirst(p -> p.name === pred.name, plan.predictors)
    for s in o.subs
        sidx = findfirst(p -> p.name === s, plan.predictors)
        sidx === nothing &&
            _fail(t.label, "composed sub-predictor $s names no predictor")
        sidx < myidx ||
            _fail(t.label, "composed sub-predictor $s must precede " *
                  "$(pred.name) (LP nodes emit in plan order)")
        sub = plan.predictors[sidx]
        all(u -> u.kind in _COMPOSED_SUB_KINDS, sub.terms) ||
            _fail(t.label, "composed sub-predictor $s must be affine " *
                  "plus varying effects (intercept/continuous/factor/matrix/" *
                  "offset/varying-effect terms only — no nested " *
                  "compositions, latents, or other summands)")
    end
    # Value leaves are scalars or whole model-level arrays (`z .+ w .* z`
    # with `z[1:K] .~ …`): their values combine with Julia broadcasting.
    known = union(_union_names(plan), _array_names(plan),
        _vector_value_names(plan))
    for c in o.scalars
        _symbol_in(c, known) ||
            _fail(t.label, "composed value leaf $c is neither a sampled " *
                  "parameter, a declared array nor an assignment")
    end
    leaves = _validate_composed_tree(o.tree, o.subs, o.scalars, t.label,
        datas)
    for c in datas
        c in leaves || _fail(t.label, "composed column $c is not a leaf " *
            "of the tree (columns are exactly the tree's data leaves)")
    end
    return nothing
end

function _validate_predictor_columns(plan::StructuralPlan)
    for pred in plan.predictors
        for t in pred.terms
            _validate_term_columns(t, pred, plan)
        end
    end
    return nothing
end

# Scalar offset values have no observation axis until preprocessing
# broadcasts them. They are assignments, never design coefficients.
_is_scalar_offset(t::TermSpec, plan::StructuralPlan) =
    t.kind === OffsetTerm &&
    _value_axes(plan, only(t.columns); data_axes = true) == Any[]

function _validate_term_columns(t::TermSpec, pred::PredictorSpec, plan::StructuralPlan)
    _is_scalar_offset(t, plan) && return nothing
    # Latent terms name a per-cell latent VECTOR (a PlateParameter), not a
    # raw/derived data column; structure validation checked its presence.
    t.kind === LatentTerm && return nothing
    # Scan summands name a recurrence + scalar coefficient in `options`, not
    # columns; structure validation checked both names.
    t.kind === ScanSummandTerm && return nothing
    for c in t.columns
        # A per-cell latent enters a design only through a ContinuousTerm
        # (a free coefficient scaling the latent vector — the SB `me`
        # mirror); every other term kind over a latent fails closed.
        if _is_plate_param(plan, c)
            t.kind === ContinuousTerm || _fail(t.label,
                "term over the latent vector $c must be a ContinuousTerm " *
                "(a free coefficient scaling the latent — got $(t.kind))")
            continue
        end
        # Compositions read retained assignments as whole values. An
        # ordinary module call may return an array or a scalar without a
        # statically known shape; it is still declared in the value graph.
        t.kind === ComposedTerm &&
            any(a -> a.name === c, plan.assignments) && continue
        # A scan trajectory is a per-observation value the scan computes.
        t.kind === ComposedTerm &&
            any(s -> c in s.states, plan.scans) && continue
        haskey(plan.columns, c) || _is_derived(plan, c) ||
            _fail(t.label, "term references missing column $c")
    end
    # FactorTerm: column presence is checked by the loop above; level
    # coverage is a LevelMap concern (_validate_levelmaps_data).
    if t.kind === ContinuousTerm || t.kind === OffsetTerm
        c = only(t.columns)
        # A latent vector is length-n by construction (like a derived
        # column); its values are parameters, never data eltypes.
        _is_plate_param(plan, c) && return nothing
        # Derived columns are length-n by construction; their eltype is
        # unknown statically (in-graph Julia errors are loud).
        _is_derived(plan, c) && return nothing
        col = _observation_column(plan.columns, c, t.label, "term column")
        if _cell_broadcast_operand(plan, c)
            col = _array_entries(col)
        elseif _holds_arrays(col)
            _fail(t.label, "column $c holds one array per entry, which an " *
                "observation reads as Julia broadcasting does: elementwise " *
                "over those arrays; read `$c[i]` in a dotted `@plate` cell " *
                "(`y[i] .~ D.(…)`) to broadcast over each entry's values. " *
                _array_entry_lowering_hint(c))
        end
        eltype(col) <: Real ||
            _fail(t.label, "column $c must be numeric")
    end
    # MatrixTerm: same per-data-column numeric rule over its (intercept-
    # free) columns. Presence rode the loop above; latents fail there
    # (ContinuousTerm-only); derived columns are length-n by
    # construction. Length-n itself rides bind (each bound column is
    # length-checked — the hcat is then safe).
    if t.kind === MatrixTerm
        for c in t.columns
            _is_derived(plan, c) && continue
            col = plan.columns[c]
            eltype(col) <: Real ||
                _fail(t.label, "column $c must be numeric")
        end
    end
    return nothing
end

"""Julia grouping levels, including a categorical column's pool order and
unobserved levels. Copy the result so binder-owned metadata never aliases
caller-owned pool storage. DataAPI's plain-vector fallback sorts uniques."""
_grouping_levels(col::AbstractVector) =
    _bind_memo(() -> Vector(DataAPI.levels(col)), :grouping_levels, col)
_grouping_levels(col::AbstractArray) = _grouping_levels(vec(col))

# One map per factor term, keyed (predictor, column), so a factor lookup
# resolves to exactly one map.
_map_key(m::LevelMap) = (m.predictor, m.column)

function _validate_levelmaps(plan::StructuralPlan)
    keys = _map_key.(plan.levelmaps)
    length(unique(keys)) == length(keys) ||
        _fail(:plan, "duplicate LevelMap keys (one map per factor term)")
    for pred in plan.predictors
        for t in pred.terms
            t.kind === FactorTerm || continue
            col = only(t.columns)
            nm = count(m -> m.predictor === pred.name && m.column === col,
                plan.levelmaps)
            nm == 1 || _fail(t.label,
                "factor term over $col in predictor $(pred.name) has no " *
                "LevelMap (surface: size it with a `c[levels($col)]` prior)")
        end
    end
    for m in plan.levelmaps
        m.source === :levels ||
            _fail(:plan, "LevelMap source must be :levels (only admitted " *
                         "levels function), got $(repr(m.source))")
        _validate_subset_shape(m)
    end
    return nothing
end

function _find_levelmap(maps::Vector{LevelMap}, pred::Symbol, col::Symbol)
    idx = findfirst(m -> m.predictor === pred && m.column === col, maps)
    return idx === nothing ? nothing : maps[idx]
end

function _validate_subset_shape(m::LevelMap)
    s = m.subset
    s === Colon() && return nothing
    s isa UnitRange{Int} ||
        s isa Vector{Int} ||
        (s isa Tuple && ((length(s) == 2 && s[1] isa Int && s[2] === :end) ||
            (length(s) == 3 && s[1] isa Int && s[2] isa Int && s[2] != 0 && s[3] === :end))) ||
        return _fail(:plan, "LevelMap subset must be `:`, a UnitRange, " *
                            "a Vector{Int}, (lo, :end), or (lo, step, :end) — got $(repr(s))")
    if s isa UnitRange{Int}
        first(s) >= 1 && first(s) <= last(s) ||
            return _fail(:plan, "LevelMap range $(repr(s)) is empty or " *
                                "starts below 1")
    elseif s isa Vector{Int}
        !isempty(s) && all(>=(1), s) ||
            return _fail(:plan, "LevelMap index list must be non-empty " *
                                "1-based positions — got $(repr(s))")
    else
        s[1] >= 1 ||
            return _fail(:plan, "LevelMap (lo, :end) needs lo ≥ 1 — " *
                                "got $(repr(s))")
    end
    return nothing
end

# Binder evaluation: Julia levels, then the subset selection
# (bounds-checked against the pool count).
function _eval_levelmaps(levelmaps::Vector{LevelMap},
        columns::AbstractDict{Symbol})
    out = LevelMap[]
    for m in levelmaps
        haskey(columns, m.column) ||
            _fail(:plan, "LevelMap addresses missing column $(m.column)")
        groupcol = columns[m.column]
        groupcol isa AbstractArray ||
            _fail(:plan, "grouping column $(m.column) must be an array")
        levels =
            try
                _grouping_levels(groupcol)
            catch err
                _fail(:plan, "grouping column $(m.column) levels not " *
                             "orderable ($err)")
            end
        push!(out, LevelMap(m.predictor, m.column,
            _apply_subset(levels, m), m.source, m.subset))
    end
    return out
end

function _apply_subset(levels::Vector, m::LevelMap)
    K = length(levels)
    s = m.subset
    vals = if s === Colon()
        levels
    elseif s isa UnitRange{Int}
        last(s) <= K || _fail(:plan,
            "LevelMap range $(repr(s)) exceeds $K observed levels of " *
            "$(m.column)")
        levels[s]
    elseif s isa Vector{Int}
        all(i -> 1 <= i <= K, s) || _fail(:plan,
            "LevelMap indices $(repr(s)) exceed $K observed levels of " *
            "$(m.column)")
        levels[s]
    elseif length(s) == 3
        indices = s[1]:s[2]:K
        all(i -> 1 <= i <= K, indices) || _fail(:plan,
            "LevelMap stepped range exceeds $K levels of $(m.column)")
        levels[indices]
    else
        lo = s[1]::Int
        # An open-ended selection can be empty, e.g. a reference-coded
        # factor with only its reference level in this binding.
        levels[lo:end]
    end
    length(unique(vals)) == length(vals) ||
        _fail(:plan, "LevelMap selects duplicate positions of " *
                     "$(m.column) — got $(repr(vals))")
    return collect(vals)
end

function _validate_levelmaps_data(plan::StructuralPlan)
    # Rows whose codes fall outside the mapped levels contribute 0 (the
    # subset is explicit on the page — e.g. reference rows under an
    # intercept); unobserved mapped levels are allowed like any
    # zero-variance column. An empty evaluated pool is valid; an unfilled
    # map over a nonempty pool still fails.
    for m in plan.levelmaps
        isempty(m.values) || continue
        isempty(only(_eval_levelmaps(LevelMap[m], plan.columns)).values) || _fail(:plan,
            "LevelMap for ($(m.predictor), $(m.column)) has no evaluated " *
            "values (bind_data fills these — hand-built bound plans must too)")
    end
    return nothing
end

# Whether a sampled parameter is provably positive for the scale-hyper
# role: `:positive` support, or an `:interval` whose lower bound is a
# non-negative literal (override tuple or the uniform family's own
# args — non-literal bounds fail closed).
function _hyper_scale_positive(p::Union{SampledParameter,ArrayParameter})
    sup = support_of(p.family, p.support_override)
    sup === :positive && return true
    sup === :interval || return false
    if p.support_override isa Tuple && p.support_override[1] === :interval
        lo = p.support_override[2]
        return lo isa Real && !(lo isa Bool) && lo >= 0
    end
    p.family === :uniform || return false
    hasproperty(p.args, :arg1) || return false
    lo = p.args.arg1
    return lo isa Real && !(lo isa Bool) && lo >= 0
end

function _validate_priors(plan::StructuralPlan)
    seen = Set{Tuple{Symbol,Symbol}}()
    rows = Dict{Tuple{Symbol,Symbol},PopulationPrior}()
    param_names = Set{Symbol}(p.name for p in plan.parameters)
    by_param = Dict{Symbol,SampledParameter}(p.name => p for p in plan.parameters)
    assign_names = Set{Symbol}(a.name for a in plan.assignments)
    for pr in plan.population_priors
        any(p -> p.name === pr.predictor, plan.predictors) ||
            _fail(:plan, "prior addresses unknown predictor $(pr.predictor)")
        key = (pr.predictor, pr.addressee)
        key in seen &&
            _fail(:plan, "duplicate prior for $key")
        push!(seen, key)
        rows[key] = pr
        pr.family in POPULATION_FAMILIES || _fail(:plan,
            "prior for $key has family $(pr.family) (admitted: " *
            "$(join(POPULATION_FAMILIES, ", ")))")
        # `:flat` contributes 0.0 and ignores location/scale/nu.
        pr.family === :flat && continue
        # `:uniform` carries finite literal bounds (location, scale) =
        # (lo, hi) with lo < hi — no hyperparameter bounds in slice 1.
        if pr.family === :uniform
            (pr.location isa Real && pr.scale isa Real &&
                isfinite(pr.location) && isfinite(pr.scale) &&
                pr.location < pr.scale) ||
                _fail(:plan, "prior for $key must be uniform with " *
                      "finite literal bounds lo < hi, got " *
                      "($(repr(pr.location)), $(repr(pr.scale)))")
            continue
        end
        # Location/scale are literals or hyperparameter names (the
        # centered-hierarchical shape). A location hyperparameter names
        # a scalar sampled parameter or scalar assignment; a scale
        # hyperparameter names a positive-support sampled parameter or a
        # scalar assignment (`b ~ Normal(0, sqrt(phi1 * R2) * tau)` —
        # its positivity is the author's, as for `Normal(0, s)` in
        # Julia). Coefficient priors are DAG sinks (nothing references
        # them, and parameters cannot reference coefficients), so the
        # new edge cannot cycle — no topological check is owed.
        _loc = pr.location
        if _loc isa Symbol
            _loc in param_names || _loc in assign_names ||
                _fail(:plan, "prior for $key has location " *
                      "hyperparameter $_loc — a location hyperparameter " *
                      "names a scalar sampled parameter or scalar " *
                      "assignment (not a data column, coefficient, or " *
                      "vector)")
        else
            isfinite(_loc) ||
                _fail(:plan, "prior for $key must be $(pr.family) " *
                      "with finite location and positive scale")
        end
        _sc = pr.scale
        if _sc isa Symbol && _sc in assign_names
            # A scalar assignment scale (in-graph value).
        elseif _sc isa Symbol
            haskey(by_param, _sc) ||
                _fail(:plan, "prior for $key has scale hyperparameter " *
                      "$_sc — a scale hyperparameter names a " *
                      "positive-support sampled parameter or a scalar " *
                      "assignment (not a data column, coefficient, or " *
                      "vector)")
            # Interval hypers count when the whole interval is
            # non-negative (the open-interval transform keeps reads
            # strictly inside, so the scale stays positive), as with
            # `Uniform(0, hi)`.
            _hyper_scale_positive(by_param[_sc]) ||
                _fail(:plan, "prior for $key has scale hyperparameter " *
                      "$_sc — a scale hyperparameter names a " *
                      "positive-support sampled parameter " *
                      "(`Exponential`, `Gamma`, `HalfNormal`, " *
                      "`HalfCauchy`, `truncated(Normal(0, s), 0, Inf)`, " *
                      "`Uniform(0, hi)`, ...)")
        else
            (isfinite(_sc) && _sc > 0) ||
                _fail(:plan, "prior for $key must be $(pr.family) " *
                      "with finite location and positive scale")
        end
        pr.family === :student_t &&
            (!(pr.nu isa Real) || !isfinite(pr.nu) || !(pr.nu > 0)) &&
            _fail(:plan, "prior for $key must be student_t with " *
                  "finite positive nu, got $(repr(pr.nu))")
    end
    for pred in plan.predictors
        # Offset, latent and scan terms carry their
        # own priors. Composed terms read priors from their sub-predictors;
        # matrix terms expand to one addressee per matrix column.
        addressees = Set{Symbol}()
        for t in pred.terms
            _parameter_term(t) && continue
            (t.kind === OffsetTerm || t.kind === LatentTerm ||
                t.kind === ScanSummandTerm ||
                t.kind === ComposedTerm) && continue
            if t.kind === MatrixTerm
                m = _find_matrix(plan, t.options.matrix)
                m === nothing && _fail(:plan,
                    "internal: matrix term $(t.label) addresses unknown " *
                    "matrix (validate_predictors should have caught this)")
                elems = _matrix_element_addressees(m)
                union!(addressees, elems)
                # One family per matrix block (data-derived widths stay in
                # one plate; only present rows are compared — missing rows
                # fail coverage below).
                present = [rows[(pred.name, e)] for e in elems
                    if haskey(rows, (pred.name, e))]
                isempty(present) || all(p -> p.family === present[1].family,
                    present) || _fail(:plan,
                    "matrix block $(t.options.matrix) of predictor " *
                    "$(pred.name) mixes prior families " *
                    "($(join(unique!(map(p -> p.family, copy(present))), ", "))) — " *
                    "one family per matrix block")
                continue
            end
            push!(addressees, t.addressee)
        end
        any(t -> t.kind === InterceptTerm && !_parameter_term(t),
            pred.terms) && push!(addressees, :Intercept)
        for a in addressees
            (pred.name, a) in seen ||
                _fail(:plan, "no prior for ($(pred.name), $a)")
        end
    end
    return nothing
end

# Non-leveled responses leave every leveled field at its default (fail
# closed: a stray level field on a Gaussian both means nothing and would
# silently change nothing — reject it).
function _validate_unleveled_fields(r::LikelihoodSpec)
    r.n_levels === nothing ||
        _fail(r.label, "only leveled families take n_levels")
    r.thresholds === nothing ||
        _fail(r.label, "only ordered families take thresholds")
    law = _location_scale_law(r.family)
    extras = law === nothing ? () : _location_scale_extra_ports(law)
    length(r.extra_predictors) == length(extras) ||
        _fail(r.label, "expected extra predictors for constructor arguments $extras")
    isempty(r.count_columns) ||
        _fail(r.label, "only Multinomial takes count_columns")
    r.ordinal_structure === nothing ||
        _fail(r.label, "only Ordinal takes ordinal_structure")
    r.discrimination === nothing ||
        _fail(r.label, "only Ordinal takes discrimination")
    isempty(r.threshold_columns) ||
        _fail(r.label, "only Ordinal takes threshold_columns")
    r.threshold_coefs === nothing ||
        _fail(r.label, "only Ordinal takes threshold_coefs")
    isempty(r.extra_responses) ||
        _fail(r.label, "only joint MvNormalCholesky takes extra_responses")
    r.factor_scales === nothing ||
        _fail(r.label, "only joint MvNormalCholesky takes factor_scales")
    r.factor_corr === nothing ||
        _fail(r.label, "only joint MvNormalCholesky takes factor_corr")
    r.mixture_family === nothing ||
        _fail(r.label, "only Mixture takes mixture_family")
    isempty(r.mixture_locs) ||
        _fail(r.label, "only Mixture takes mixture_locs")
    isempty(r.mixture_scales) ||
        _fail(r.label, "only Mixture takes mixture_scales")
    r.mixture_weights === nothing ||
        _fail(r.label, "only Mixture takes mixture_weights")
    return nothing
end

# Leveled-field rules follow the response family, independently of whether
# its location is a predictor or a latent value. Non-leveled families leave every leveled
# field at its default. `used_predictors` gains categorical tail predictors.
function _validate_leveled_fields(r::LikelihoodSpec, plan::StructuralPlan,
        used_predictors::Set{Symbol})
    _is_leveled_family(r.family) || return _validate_unleveled_fields(r)
    r.family === CategoricalLogitFam &&
        return _validate_categorical_fields(r, plan, used_predictors)
    return _validate_ordered_fields(r, plan, used_predictors)
end

function _validate_categorical_fields(r::LikelihoodSpec, plan::StructuralPlan,
        used_predictors::Set{Symbol})
    for q in r.extra_predictors
        any(p -> p.name === q, plan.predictors) ||
            _fail(r.label, "extra predictor $q is not a plan predictor")
        push!(used_predictors, q)
    end
    all_preds = [r.predictor; r.extra_predictors...]
    length(unique(all_preds)) == length(all_preds) ||
        _fail(r.label, "categorical predictors repeat a predictor " *
            "($(join(all_preds, ", "))) — one linear predictor per non-reference class")
    k_struct = length(all_preds) + 1
    r.n_levels === nothing || r.n_levels == k_struct || _fail(r.label,
        "n_levels $(r.n_levels) disagrees with the $(length(all_preds)) " *
        "categorical predictors (K = predictors + 1 = $k_struct)")
    return _validate_categorical_unused_fields(r)
end

# `y .~ CategoricalLogit.(eachrow(E))` / `eachcol(E)`: `predictor` names the
# logit matrix value, read whole; each slice is one observation's K−1
# non-reference logits, so K is the slice length + 1 when the model runs.
function _validate_categorical_slices_response(r::LikelihoodSpec,
        plan::StructuralPlan)
    r.link === LogitLink || _fail(r.label,
        "a CategoricalLogit response uses the logit link (got $(r.link))")
    r.logit_slices in (:rows, :cols) || _fail(r.label,
        "logit_slices is :rows or :cols, got $(repr(r.logit_slices))")
    _find_matrix(plan, r.predictor) !== nothing ||
        _plan_value_name(plan, r.predictor) || _fail(r.label,
            "categorical logits $(r.predictor) name no value — bind it as " *
            "data or define it (`$(r.predictor) = X * B`)")
    isempty(r.extra_predictors) || _fail(r.label,
        "categorical logit slices take no extra_predictors: each slice " *
        "holds every non-reference logit")
    r.n_levels === nothing || _fail(r.label,
        "categorical logit slices take no n_levels: K is the slice " *
        "length + 1 when the model runs")
    r.mi_jobs === nothing || _fail(r.label,
        "`mi()` missingness does not select categorical logit slices yet; " *
        "a missing response (`missing` entries) is omitted automatically")
    return _validate_categorical_unused_fields(r)
end

function _validate_categorical_unused_fields(r::LikelihoodSpec)
    r.thresholds === nothing ||
        _fail(r.label, "CategoricalLogit takes no thresholds")
    isempty(r.count_columns) ||
        _fail(r.label, "CategoricalLogit takes no count_columns")
    r.ordinal_structure === nothing ||
        _fail(r.label, "CategoricalLogit takes no ordinal_structure")
    r.discrimination === nothing ||
        _fail(r.label, "CategoricalLogit takes no discrimination")
    isempty(r.threshold_columns) ||
        _fail(r.label, "CategoricalLogit takes no threshold_columns")
    r.threshold_coefs === nothing ||
        _fail(r.label, "CategoricalLogit takes no threshold_coefs")
    isempty(r.extra_responses) ||
        _fail(r.label, "CategoricalLogit takes no extra_responses")
    r.factor_scales === nothing ||
        _fail(r.label, "CategoricalLogit takes no factor_scales")
    r.factor_corr === nothing ||
        _fail(r.label, "CategoricalLogit takes no factor_corr")
    r.mixture_family === nothing ||
        _fail(r.label, "CategoricalLogit takes no mixture_family")
    isempty(r.mixture_locs) ||
        _fail(r.label, "CategoricalLogit takes no mixture_locs")
    isempty(r.mixture_scales) ||
        _fail(r.label, "CategoricalLogit takes no mixture_scales")
    r.mixture_weights === nothing ||
        _fail(r.label, "CategoricalLogit takes no mixture_weights")
    return nothing
end

function _validate_ordered_fields(r::LikelihoodSpec, plan::StructuralPlan,
        used_predictors::Set{Symbol})
    r.thresholds === nothing && _fail(r.label,
        "an ordered response requires its thresholds vector")
    ti = findfirst(p -> p.name === r.thresholds, plan.vector_parameters)
    tp = ti === nothing ? nothing : plan.vector_parameters[ti]
    want_ordered = r.family === OrderedLogisticFam ||
        r.ordinal_structure === :cumulative
    want_plain = r.family === OrdinalFam && r.ordinal_structure === :stopping
    if r.family === OrdinalFam
        r.ordinal_structure in (:cumulative, :stopping) || _fail(r.label,
            "Ordinal takes ordinal_structure :cumulative or :stopping, got " *
            "$(repr(r.ordinal_structure))")
    else
        r.ordinal_structure === nothing ||
            _fail(r.label, "OrderedLogistic takes no ordinal_structure")
    end
    (want_ordered || want_plain) || _fail(r.label,
        "internal: ordinal structure $(r.ordinal_structure) unresolved")
    tp === nothing || haskey(_VECTOR_ELEMENT_FAMILIES, tp.family) || _fail(r.label,
        "thresholds $(tp.name) is $(tp.family) but this response needs " *
        "a real-support vector element prior")
    if tp !== nothing && r.n_levels !== nothing && tp.size isa Int
        tp.size == r.n_levels - 1 || _fail(r.label,
            "thresholds size $(tp.size) disagrees with n_levels " *
            "$(r.n_levels) (thresholds number K−1)")
    end
    r.n_levels === nothing || r.n_levels >= 1 || _fail(r.label,
        "n_levels must be ≥ 1, got $(r.n_levels)")
    isempty(r.extra_predictors) ||
        _fail(r.label, "an ordered response takes no extra_predictors")
    isempty(r.count_columns) ||
        _fail(r.label, "an ordered response takes no count_columns")
    isempty(r.extra_responses) ||
        _fail(r.label, "an ordered response takes no extra_responses")
    r.factor_scales === nothing ||
        _fail(r.label, "an ordered response takes no factor_scales")
    r.factor_corr === nothing ||
        _fail(r.label, "an ordered response takes no factor_corr")
    r.mixture_family === nothing ||
        _fail(r.label, "an ordered response takes no mixture_family")
    isempty(r.mixture_locs) ||
        _fail(r.label, "an ordered response takes no mixture_locs")
    isempty(r.mixture_scales) ||
        _fail(r.label, "an ordered response takes no mixture_scales")
    r.mixture_weights === nothing ||
        _fail(r.label, "an ordered response takes no mixture_weights")
    _validate_ordinal_extras(r, plan, used_predictors)
    return nothing
end

# Ordinal-only extras: discrimination (a positive literal, a data
# column resolved at bind, or a modeled scale with support checked at
# execution), per-threshold design columns (StoppingRatio only: cumulative
# category-specific effects can break monotonicity), and their coefficient
# matrix (a `:vector_normal` vector parameter packing (K−1)×p, required
# exactly when design columns are present).
function _validate_ordinal_extras(r::LikelihoodSpec, plan::StructuralPlan,
        used_predictors::Set{Symbol})
    if r.family !== OrdinalFam
        r.discrimination === nothing ||
            _fail(r.label, "only Ordinal takes discrimination")
        isempty(r.threshold_columns) ||
            _fail(r.label, "only Ordinal takes threshold_columns")
        r.threshold_coefs === nothing ||
            _fail(r.label, "only Ordinal takes threshold_coefs")
        return nothing
    end
    d = r.discrimination
    if d isa ScalePredictorRef
        any(p -> p.name === d.predictor, plan.predictors) || _fail(r.label,
            "ordinal discrimination predictor $(d.predictor) is missing")
        push!(used_predictors, d.predictor)
    elseif d isa Real
        (isfinite(d) && d > 0) || _fail(r.label,
            "ordinal discrimination must be finite and strictly positive, " *
            "got $(repr(d))")
    elseif d isa Symbol
        si = findfirst(p -> p.name === d, plan.predictors)
        if si !== nothing
            push!(used_predictors, d)
        end
        # else a data column — resolved at bind.
    elseif d !== nothing
        _fail(r.label, "ordinal discrimination must be a positive literal, " *
            "a data column, or a log-link predictor, got $(repr(d))")
    end
    if !isempty(r.threshold_columns)
        r.ordinal_structure === :stopping || _fail(r.label,
            "per_threshold is supported for StoppingRatio() only; " *
            "unrestricted cumulative category-specific effects can make " *
            "cumulative probabilities non-monotone")
        length(unique(r.threshold_columns)) == length(r.threshold_columns) ||
            _fail(r.label, "threshold columns repeat a column " *
                "($(join(r.threshold_columns, ", ")))")
        r.threshold_coefs === nothing && _fail(r.label,
            "threshold columns require their threshold_coefs vector parameter")
        cp = only(p for p in plan.vector_parameters
            if p.name === r.threshold_coefs)
        cp.family === :vector_normal || _fail(r.label,
            "threshold_coefs $(cp.name) must be :vector_normal, got " *
            "$(cp.family)")
        if r.n_levels !== nothing && cp.size !== nothing
            want = (r.n_levels - 1) * length(r.threshold_columns)
            cp.size == want || _fail(r.label,
                "threshold_coefs size $(cp.size) disagrees with n_levels " *
                "$(r.n_levels) × $(length(r.threshold_columns)) columns " *
                "(packs (K−1)×p = $want)")
        end
    elseif r.threshold_coefs !== nothing
        _fail(r.label, "threshold_coefs without threshold_columns is " *
            "meaningless — drop it or add the design columns")
    end
    if r.threshold_effects !== nothing
        r.ordinal_structure === :stopping || _fail(r.label,
            "matrix threshold effects for cumulative responses are not " *
            "built yet (row cutpoints must remain ordered)")
        isempty(r.threshold_columns) && r.threshold_coefs === nothing ||
            _fail(r.label, "use either a threshold-effect matrix or the " *
                "legacy threshold design, never both")
        name = r.threshold_effects
        plan.n_obs == 0 || haskey(plan.columns, name) || _is_derived(plan, name) ||
            any(a -> a.name === name, plan.assignments) ||
            any(a -> a.name === name, plan.array_parameters) ||
            _fail(r.label, "threshold-effect matrix $name is undeclared")
    end
    return nothing
end

# Simplex-location responses (no linear predictor): Multinomial names its
# count tail + trials; Categorical names an Int response. Both name their
# shared-simplex vector parameter in `predictor`, use IdentityLink (probs
# are used as-is — no link applies), and skip the triple.
function _validate_simplex_response(r::LikelihoodSpec, plan::StructuralPlan)
    r.link === IdentityLink || _fail(r.label,
        "a simplex response uses IdentityLink (probs are used as-is), got " *
        "$(r.link)")
    any(p -> p.name === r.predictor && p.family === :simplex_dirichlet,
        plan.vector_parameters) || _fail(r.label,
        "a simplex response names its :simplex_dirichlet vector parameter " *
        "in `predictor`, got $(r.predictor)")
    r.thresholds === nothing ||
        _fail(r.label, "a simplex response takes no thresholds")
    isempty(r.extra_predictors) ||
        _fail(r.label, "a simplex response takes no extra_predictors")
    r.ordinal_structure === nothing ||
        _fail(r.label, "a simplex response takes no ordinal_structure")
    r.discrimination === nothing ||
        _fail(r.label, "a simplex response takes no discrimination")
    isempty(r.threshold_columns) ||
        _fail(r.label, "a simplex response takes no threshold_columns")
    r.threshold_coefs === nothing ||
        _fail(r.label, "a simplex response takes no threshold_coefs")
    isempty(r.extra_responses) ||
        _fail(r.label, "a simplex response takes no extra_responses")
    r.factor_scales === nothing ||
        _fail(r.label, "a simplex response takes no factor_scales")
    r.factor_corr === nothing ||
        _fail(r.label, "a simplex response takes no factor_corr")
    r.mixture_family === nothing ||
        _fail(r.label, "a simplex response takes no mixture_family")
    isempty(r.mixture_locs) ||
        _fail(r.label, "a simplex response takes no mixture_locs")
    isempty(r.mixture_scales) ||
        _fail(r.label, "a simplex response takes no mixture_scales")
    r.mixture_weights === nothing ||
        _fail(r.label, "a simplex response takes no mixture_weights")
    if r.family === MultinomialFam
        all_count = [r.response; r.count_columns...]
        length(unique(all_count)) == length(all_count) ||
            _fail(r.label, "multinomial count columns repeat a column " *
                "($(join(all_count, ", ")))")
        k_struct = length(all_count)
        r.n_levels === nothing || r.n_levels == k_struct || _fail(r.label,
            "n_levels $(r.n_levels) disagrees with the $k_struct count " *
            "columns")
        r.trials === nothing && _fail(r.label,
            "Multinomial response requires trials (Int column or literal)")
    else
        isempty(r.count_columns) ||
            _fail(r.label, "Categorical takes no count_columns")
        r.trials === nothing ||
            _fail(r.label, "Categorical takes no trials")
        r.n_levels === nothing || r.n_levels >= 1 || _fail(r.label,
            "n_levels must be ≥ 1, got $(r.n_levels)")
    end
    if r.range isa UnitRange
        (r.mi_jobs === nothing ? first(r.range) == 1 : first(r.range) >= 1) || _fail(r.label,
            "response range must start at 1 (got $(r.range)) — " *
            "ranges cover eachindex exactly, no partial windows")
        length(r.range) >= 1 || _fail(r.label,
            "response range $(r.range) is empty")
    end
    return nothing
end

# Prob-space Binomial responses (SB `binomial(n, theta)` with a Beta prior,
# the Rate family): no linear predictor — the location names the
# scalar probability in `predictor`, or an identity-link value predictor.
# A fixed probability contributes likelihood without a coordinate.
function _validate_binomial_prob_response(r::LikelihoodSpec, plan::StructuralPlan)
    r.link === IdentityLink || _fail(r.label,
        "a prob-space Binomial response uses IdentityLink (probs are used " *
        "as-is), got $(r.link)")
    pred = findfirst(p -> p.name === r.predictor, plan.predictors)
    pred !== nothing && plan.predictors[pred].link === IdentityLink && return nothing
    i = findfirst(p -> p.name === r.predictor, plan.parameters)
    i === nothing && _fail(r.label,
        "a prob-space Binomial response names its Beta-sampled probability " *
        "in `predictor` (`theta ~ Beta(...)` in the model), got " *
        "$(r.predictor)")
    plan.parameters[i].family === :beta || _fail(r.label,
        "a prob-space Binomial probability is Beta-sampled, got " *
        "$(r.predictor) ~ $(plan.parameters[i].family)")
    return nothing
end

# Zero-inflated prob-space Binomial (the BinomialProb precedent plus the
# ZIP zi slot): the location names a Beta-sampled scalar probability in
# `predictor`, trials ride the shared Binomial rule, and zi (structural-zero
# probability, parameter or literal) is checked by `_validate_zi`.
function _validate_zib_response(r::LikelihoodSpec, plan::StructuralPlan)
    any(p -> p.name === r.predictor, plan.predictors) && return nothing
    any(p -> p.name === r.predictor, plan.parameters) ||
        _fail(r.label, "zero-inflated Binomial probability is undeclared")
    return nothing
end

# Joint correlated-outcomes responses (`eachrow(hcat(y1, …, yK)) .~
# MvNormalCholesky.(eachrow(hcat(mu1, …, muK)), Ref(L))`): K outcome columns (lead +
# tail) with K identity-link mean predictors (lead + `extra_predictors`,
# reused from the CategoricalLogit shape) and one LKJ factor (scales +
# Cholesky pieces linked explicitly). Widths are structural (K =
# 1 + length(extra_responses)) — no `n_levels`, no bind-time inference.
# Scalar/data-column means route through offset-only predictors
# emitter-side; row weights stay planned (no SB joint semantics to mirror).
function _joint_factor_arrays(r::LikelihoodSpec, plan::StructuralPlan)
    ci = findfirst(p -> p.name === r.factor_corr, plan.array_parameters)
    ci === nothing && return nothing
    cp = plan.array_parameters[ci]
    r.factor_kind === :unit && return (nothing, cp)
    if r.factor_kind === :scalar_scale
        si = findfirst(p -> p.name === r.factor_scales, plan.parameters)
        si === nothing && return nothing
        return (plan.parameters[si], cp)
    end
    si = findfirst(p -> p.name === r.factor_scales, plan.array_parameters)
    si === nothing && return nothing
    return (plan.array_parameters[si], cp)
end

function _joint_absent_width(plan::StructuralPlan, r::LikelihoodSpec)
    w = _joint_structural_width(r)
    w !== nothing && return w
    ci = findfirst(p -> p.name === r.factor_corr, plan.array_parameters)
    if ci !== nothing
        cp = plan.array_parameters[ci]
        if length(cp.dims) == 2
            d = cp.dims[1]
            d isa Int && return max(d, 1)
            try
                return max(_array_dim_size(plan, cp, d), 1)
            catch
            end
        end
    end
    return 1
end

function _validate_joint_response(r::LikelihoodSpec, plan::StructuralPlan,
        used_predictors::Set{Symbol})
    r.link === IdentityLink || _fail(r.label,
        "a joint response uses IdentityLink (means enter the MvNormal " *
        "directly — no link applies), got $(r.link)")
    r.joint_outcomes in (nothing, :matrix, :matrix_means) || _fail(r.label,
        "joint_outcomes must be nothing, :matrix or :matrix_means, got " *
        "$(repr(r.joint_outcomes))")
    r.factor_kind in (nothing, :col_scale, :scalar_scale, :unit) || _fail(r.label,
        "factor_kind must be nothing, :col_scale, :scalar_scale or :unit, got " *
        "$(repr(r.factor_kind))")
    K = nothing
    if r.joint_outcomes === nothing
        outcomes = [r.response; r.extra_responses...]
        length(unique(outcomes)) == length(outcomes) ||
            _fail(r.label, "joint outcome columns repeat a column " *
                "($(join(outcomes, ", ")))")
        K = length(outcomes)
        preds = [r.predictor; r.extra_predictors...]
        length(preds) == K || _fail(r.label,
            "joint response has $K outcomes but $(length(preds)) mean " *
            "predictors (one identity-link predictor per outcome)")
        length(unique(preds)) == length(preds) ||
            _fail(r.label, "joint mean predictors repeat a predictor " *
                "($(join(preds, ", "))) — one linear predictor per outcome")
        for q in preds
            i = findfirst(p -> p.name === q, plan.predictors)
            i === nothing && _fail(r.label,
                "joint mean predictor $q is not a plan predictor")
            push!(used_predictors, q)
        end
    elseif r.joint_outcomes === :matrix
        isempty(r.extra_responses) || _fail(r.label,
            "a matrix-outcome joint response takes no extra_responses")
        preds = [r.predictor; r.extra_predictors...]
        K = length(preds)
        length(unique(preds)) == length(preds) ||
            _fail(r.label, "joint mean predictors repeat a predictor " *
                "($(join(preds, ", "))) — one linear predictor per outcome")
        for q in preds
            i = findfirst(p -> p.name === q, plan.predictors)
            i === nothing && _fail(r.label,
                "joint mean predictor $q is not a plan predictor")
            push!(used_predictors, q)
        end
    else
        isempty(r.extra_responses) || _fail(r.label,
            "a matrix-outcome joint response takes no extra_responses")
        isempty(r.extra_predictors) || _fail(r.label,
            "a matrix-mean joint response takes no extra_predictors")
        _find_matrix(plan, r.predictor) !== nothing ||
            _plan_value_name(plan, r.predictor) || _fail(r.label,
                "joint mean matrix $(r.predictor) names no value — bind it " *
                "as data or define it")
    end
    r.factor_corr === nothing && _fail(r.label,
        "a joint response requires its factor_corr vector parameter")
    if r.factor_kind === :unit
        r.factor_scales === nothing || _fail(r.label,
            "a unit-scale joint response takes no factor_scales")
    else
        r.factor_scales === nothing && _fail(r.label,
            "a joint response requires its factor_scales vector parameter")
    end
    ap = _joint_factor_arrays(r, plan)
    if ap !== nothing
        sp, cp = ap
        cp.family === :lkj_cholesky && length(cp.dims) == 2 && cp.dims[1] == cp.dims[2] ||
            _fail(r.label, "joint correlation $(cp.name) must be a square LKJCholesky factor")
        _lkj_uplo(cp) === 'L' || _fail(r.label,
            "joint covariance uses a lower LKJCholesky factor")
        if K !== nothing && cp.dims[1] isa Int && cp.dims[1] != K
            _fail(r.label, "joint correlation $(cp.name) must be a $K×$K LKJCholesky factor")
        end
        if r.factor_kind === :scalar_scale
            _hyper_scale_positive(sp) || _fail(r.label,
                "joint scalar scale $(sp.name) must have positive support")
        elseif sp !== nothing
            length(sp.dims) == 1 || _fail(r.label,
                "joint scale vector $(sp.name) must be one-dimensional")
            if K !== nothing && sp.dims[1] isa Int && sp.dims[1] != K
                _fail(r.label,
                    "joint scale vector $(sp.name) must have the $K outcome entries")
            end
            if sp.dims[1] isa Int && cp.dims[1] isa Int && sp.dims[1] != cp.dims[1]
                _fail(r.label,
                    "joint scale vector $(sp.name) size $(sp.dims[1]) disagrees " *
                    "with joint correlation $(cp.name) size $(cp.dims[1])")
            end
            _hyper_scale_positive(sp) || _fail(r.label,
                "joint scale vector $(sp.name) must have positive support")
        end
    else
        r.factor_kind === nothing || _fail(r.label,
            "factor_kind $(repr(r.factor_kind)) requires array-declared factor parameters")
        K === nothing && _fail(r.label,
            "a matrix-mean joint response requires array-declared factor parameters")
        si = findfirst(p -> p.name === r.factor_scales, plan.vector_parameters)
        si === nothing && _fail(r.label,
            "factor_scales $(r.factor_scales) is not a vector parameter")
        ci = findfirst(p -> p.name === r.factor_corr, plan.vector_parameters)
        ci === nothing && _fail(r.label,
            "factor_corr $(r.factor_corr) is not a vector parameter")
        sp, cp = plan.vector_parameters[si], plan.vector_parameters[ci]
        sp.family === :positive_exponential || _fail(r.label,
            "factor_scales $(sp.name) must be :positive_exponential, got " *
            "$(sp.family)")
        cp.family === :cholesky_corr_lkj || _fail(r.label,
            "factor_corr $(cp.name) must be :cholesky_corr_lkj, got " *
            "$(cp.family)")
        sp.size == K || _fail(r.label,
            "factor_scales size $(sp.size) disagrees with the $K joint outcomes")
        cp.size == K || _fail(r.label,
            "factor_corr size $(cp.size) disagrees with the $K joint outcomes")
    end
    r.n_levels === nothing ||
        _fail(r.label,
            "a joint response takes no n_levels (widths are structural)")
    r.thresholds === nothing ||
        _fail(r.label, "a joint response takes no thresholds")
    isempty(r.count_columns) ||
        _fail(r.label, "a joint response takes no count_columns")
    r.ordinal_structure === nothing ||
        _fail(r.label, "a joint response takes no ordinal_structure")
    r.discrimination === nothing ||
        _fail(r.label, "a joint response takes no discrimination")
    isempty(r.threshold_columns) ||
        _fail(r.label, "a joint response takes no threshold_columns")
    r.threshold_coefs === nothing ||
        _fail(r.label, "a joint response takes no threshold_coefs")
    r.mixture_family === nothing ||
        _fail(r.label, "a joint response takes no mixture_family")
    isempty(r.mixture_locs) ||
        _fail(r.label, "a joint response takes no mixture_locs")
    isempty(r.mixture_scales) ||
        _fail(r.label, "a joint response takes no mixture_scales")
    r.mixture_weights === nothing ||
        _fail(r.label, "a joint response takes no mixture_weights")
    r.trials === nothing ||
        _fail(r.label, "a joint response takes no trials")
    r.weights === nothing ||
        _fail(r.label, "joint responses take no weights " *
            "(row weights on a joint density are planned)")
    if r.range isa UnitRange
        (r.mi_jobs === nothing ? first(r.range) == 1 : first(r.range) >= 1) || _fail(r.label,
            "response range must start at 1 (got $(r.range)) — " *
            "ranges cover eachindex exactly, no partial windows")
        length(r.range) >= 1 || _fail(r.label,
            "response range $(r.range) is empty")
    end
    return nothing
end

# Finite-mixture component families admitted in v1 (the D3/slice-2 scalar
# families under their primary link; probit/cloglog are follow-ups).
const _MIXTURE_V1_FAMILIES = (GaussianFam, BernoulliLogitFam, PoissonLogFam,
    BinomialLogitFam, NegativeBinomial2Fam, GammaLogFam, BetaLogitFam)

_mixture_canon_link(f::LikelihoodFamily) =
    f === GaussianFam ? IdentityLink :
    f === BernoulliLogitFam ? LogitLink :
    f === PoissonLogFam ? LogLink :
    f === BinomialLogitFam ? LogitLink :
    f === NegativeBinomial2Fam ? LogLink :
    f === GammaLogFam ? LogLink :
    f === BetaLogitFam ? LogitLink :
    throw(ContractValidationError("internal: mixture link for $f unresolved"))

function _validate_mixture_weights(r::LikelihoodSpec, w, K::Int)
    w isa AbstractVector{<:Real} ||
        _fail(r.label, "mixture weights must be a numeric probability vector")
    length(w) == K || _fail(r.label, "mixture has $K components but $(length(w)) weights")
    all(isfinite, w) || _fail(r.label, "mixture weights must be finite")
    all(>=(0), w) || _fail(r.label, "mixture weights must be nonnegative")
    isapprox(sum(w), 1.0; atol = 1e-8) ||
        _fail(r.label, "mixture weights must sum to 1 (got $(sum(w)))")
    return nothing
end

# A literal component location: finite, and inside the family's
# constrained domain (bare params/literals skip link inversion, so the
# value itself must be valid — the SB runtime-domain mirror).
function _validate_mixture_literal_loc(r::LikelihoodSpec, f::LikelihoodFamily,
        k::Int, v::Real)
    v isa Bool && _fail(r.label,
        "mixture component $k location is Boolean — locations are numeric")
    isfinite(v) || _fail(r.label,
        "mixture component $k location must be finite")
    if f === BernoulliLogitFam || f === BinomialLogitFam
        (0 <= v <= 1) || _fail(r.label,
            "mixture component $k location $v is not a probability " *
            "(bare Bernoulli/Binomial locations are constrained-scale)")
    elseif f === PoissonLogFam || f === NegativeBinomial2Fam
        v >= 0 || _fail(r.label,
            "mixture component $k location $v is negative " *
            "(bare Poisson/NB2 locations are constrained-scale means)")
    elseif f === GammaLogFam
        v > 0 || _fail(r.label,
            "mixture component $k location $v is not positive " *
            "(bare Gamma locations are constrained-scale means)")
    elseif f === BetaLogitFam
        (0 < v < 1) || _fail(r.label,
            "mixture component $k location $v is not inside (0, 1) " *
            "(bare Beta locations are constrained-scale means)")
    end
    return nothing
end

# A complement pair is a probability vector exactly when its sampled value
# stays in [0, 1]. Use the same transform and effective bounds as the layout:
# a Uniform or a bounded/truncated prior can satisfy this without having the
# natural `:unit` family tag. Data-derived bounds are checked again after
# binding; parameter-dependent bounds cannot prove this condition.
function _mixture_weight_has_unit_support(p::SampledParameter, plan::StructuralPlan)
    haskey(SAMPLED_SUPPORT, p.family) || return false
    override = _bound_override(plan, p.support_override)
    args = p.family === :uniform ?
        map(x -> _layout_bound(plan, x), p.args) : p.args
    transform, lo, hi = _entry_transform(p.family, override, args)
    transform === :logistic && return true
    transform === :interval || return false
    within_unit(x) = x isa Real ? 0 <= x <= 1 : !isbound(plan)
    return within_unit(lo) && within_unit(hi)
end

function _validate_mixture_complement_support(r::LikelihoodSpec, plan::StructuralPlan)
    w = r.mixture_weights
    w isa MixtureComplementWeights || return nothing
    pi = findfirst(p -> p.name === w.param, plan.parameters)
    pi === nothing && _fail(r.label,
        "complement-pair mixture weight $(w.param) is not a sampled parameter")
    p = plan.parameters[pi]
    _mixture_weight_has_unit_support(p, plan) ||
        _fail(r.label,
            "complement-pair mixture weight $(w.param) must have support " *
            "within [0, 1], got $(p.family) with arguments $(p.args) " *
            "and support override $(p.support_override)")
    return nothing
end

# A finite-mixture response (SB `y ~ MixtureModel(comps, w)` mirror):
# Legacy same-family slots or per-component constructor graphs, validated whole. The
# anchor in `predictor` is never resolved here (it may name a
# parameter); component predictors join `used_predictors` like any
# location/scale predictor. Sharing one predictor across components is
# unambiguous and admitted.
function _validate_mixture_response(r::LikelihoodSpec, plan::StructuralPlan,
        used_predictors::Set{Symbol})
    f = r.mixture_family
    K = _mixture_component_count(r)
    if isempty(r.mixture_components)
        f === nothing && _fail(r.label,
            "a mixture response requires its mixture_family")
        f in _MIXTURE_V1_FAMILIES || _fail(r.label,
            "mixture components over $f are not admitted in v1 (admitted: " *
            "Gaussian/identity, Bernoulli-logit, Poisson-log, Binomial-logit, " *
            "NB2-log, Gamma-log, Beta-logit)")
        K >= 1 || _fail(r.label, "a mixture response needs ≥ 1 component")
        length(r.mixture_scales) == K || _fail(r.label,
            "mixture has $K locations but $(length(r.mixture_scales)) scales " *
            "(one scale slot per component)")
        loc_preds = Symbol[]
        for (k, loc) in enumerate(r.mixture_locs)
            if loc isa Real
                _validate_mixture_literal_loc(r, f, k, loc)
            elseif loc isa Symbol
                i = findfirst(p -> p.name === loc, plan.predictors)
                if i !== nothing
                    pred = plan.predictors[i]
                    (f, r.link, pred.link) in ADMITTED_TRIPLES || _fail(r.label,
                        "mixture component $k link triple ($f, $(r.link), " *
                        "$(pred.link)) not admitted")
                    push!(used_predictors, loc)
                    push!(loc_preds, loc)
                elseif any(p -> p.name === loc, plan.parameters)
                    nothing # A sampled scalar parameter: constrained-scale, prior-owned.
                elseif any(a -> a.name === loc, plan.assignments)
                    _fail(r.label, "mixture component $k location $loc is a " *
                        "scalar assignment — v1 locations are predictors, " *
                        "sampled parameters, or literals")
                else
                    _fail(r.label, "mixture component $k location $loc is not " *
                        "a predictor, sampled parameter, or literal")
                end
            else
                _fail(r.label, "mixture component $k location has no lowering " *
                    "(predictor, sampled parameter, or literal)")
            end
        end
        need = _scale_need(f)
        for (k, s) in enumerate(r.mixture_scales)
            if need === nothing
                s === nothing || _fail(r.label,
                    "mixture component $k takes no scale auxiliary ($f " *
                    "components carry location only)")
            else
                s === nothing &&
                    _fail(r.label, "$need (mixture component $k)")
            end
            s isa Bool && _fail(r.label,
                "mixture component $k scale is Boolean — scales are numeric")
            _validate_scale_use(r, plan, s, "mixture component $k scale", f,
                loc_preds)
            s isa ScalePredictorRef && push!(used_predictors, s.predictor)
        end
    else
        for component in r.mixture_components, value in _value_symbols(component.args.rhs)
            if any(p -> p.name === value, plan.predictors)
                push!(used_predictors, value)
            elseif value ∉ _all_names(plan) && !haskey(plan.columns, value)
                _fail(r.label, "mixture component references unknown value $value")
            end
        end
    end
    w = r.mixture_weights
    w === nothing && _fail(r.label,
        "a mixture response requires its mixture_weights (a literal " *
        "length-K vector, a simplex parameter, or a complement pair)")
    if w isa Symbol
        vi = findfirst(p -> p.name === w, plan.vector_parameters)
        if vi === nothing
            # A shared input vector is checked when bound, just as a literal.
            if isbound(plan)
                haskey(plan.columns, w) || _fail(r.label, "mixture weights $w are not bound")
                _validate_mixture_weights(r, plan.columns[w], K)
            end
        else
            vp = plan.vector_parameters[vi]
            vp.family === :simplex_dirichlet || _fail(r.label,
                "mixture weights $w must be :simplex_dirichlet, got $(vp.family)")
            count = vp.args.arg1 isa AbstractVector ? length(vp.args.arg1) : vp.size
            count === nothing || count == K || _fail(r.label,
                "mixture weights concentration length $count disagrees with the $K components")
        end
    elseif w isa MixtureComplementWeights
        K == 2 || _fail(r.label,
            "complement-pair mixture weights take exactly 2 components " *
            "(got $K)")
        _validate_mixture_complement_support(r, plan)
    elseif w isa Union{MixtureWeightRows,MixtureWeightValue}
        !isbound(plan) || w.name in _all_name_set(plan) || haskey(plan.columns, w.name) || _fail(r.label,
            "mixture weights reference undeclared value $(w.name)")
    else
        _validate_mixture_weights(r, w, K)
    end
    r.scale === nothing ||
        _fail(r.label, "a mixture response carries no top-level scale " *
            "(scales ride the per-component mixture_scales)")
    _validate_evidence_structure(r, plan)
    r.n_levels === nothing ||
        _fail(r.label,
            "a mixture response takes no n_levels (widths are structural)")
    r.thresholds === nothing ||
        _fail(r.label, "a mixture response takes no thresholds")
    isempty(r.extra_predictors) ||
        _fail(r.label, "a mixture response takes no extra_predictors " *
            "(locations ride mixture_locs)")
    isempty(r.count_columns) ||
        _fail(r.label, "a mixture response takes no count_columns")
    r.ordinal_structure === nothing ||
        _fail(r.label, "a mixture response takes no ordinal_structure")
    r.discrimination === nothing ||
        _fail(r.label, "a mixture response takes no discrimination")
    isempty(r.threshold_columns) ||
        _fail(r.label, "a mixture response takes no threshold_columns")
    r.threshold_coefs === nothing ||
        _fail(r.label, "a mixture response takes no threshold_coefs")
    isempty(r.extra_responses) ||
        _fail(r.label, "a mixture response takes no extra_responses")
    r.factor_scales === nothing ||
        _fail(r.label, "a mixture response takes no factor_scales")
    r.factor_corr === nothing ||
        _fail(r.label, "a mixture response takes no factor_corr")
    if f === BinomialLogitFam
        (r.trials !== nothing || length(r.mixture_trials) == K) ||
            _fail(r.label, "mixture over Binomial requires shared trials or one trials use per component")
        isempty(r.mixture_trials) || (r.trials === nothing && length(r.mixture_trials) == K) ||
            _fail(r.label, "Binomial mixture trials must use either a shared argument or exactly $K component arguments")
    else
        (r.trials === nothing && isempty(r.mixture_trials)) ||
            _fail(r.label, "only Binomial mixtures take trials")
    end
    return nothing
end

# Case-A `mi()` responses a linear predictor observes through packed obs
# slices: these columns ride the managed exemption (the kernel-managed
# precedent), validated under mi rules instead of the uniform-`n_obs`
# rule. The exemption names exactly the columns the `mi_jobs` field
# points at, so a stray caller column cannot hide behind it.
_mi_packed_columns(r::LikelihoodSpec) = [r.response; r.count_columns; r.extra_responses]

function _mi_managed_columns(plan::StructuralPlan)
    out = Set{Symbol}()
    for r in plan.responses
        r.mi_jobs === nothing && continue
        union!(out, _mi_packed_columns(r))
        push!(out, r.mi_jobs)
    end
    return out
end

# Runs first in the per-response loop: every special predictor shape
# (scan/plate/simplex/joint) `continue`s past the standard checks,
# so the mi gate must precede them all.
function _validate_mi_structure(r::LikelihoodSpec, plan::StructuralPlan)
    r.mi_jobs === nothing && return nothing
    r.mi_jobs ∉ _mi_packed_columns(r) ||
        _fail(r.label, "mi() Jobs column $(r.mi_jobs) must differ from " *
              "every packed response column")
    return nothing
end

function _validate_mi_data(r::LikelihoodSpec, plan::StructuralPlan)
    r.mi_jobs === nothing && return nothing
    haskey(plan.columns, r.mi_jobs) ||
        _fail(r.label, "mi() Jobs column $(r.mi_jobs) missing")
    jobs = plan.columns[r.mi_jobs]
    jobs isa AbstractVector ||
        _fail(r.label, "mi() Jobs column $(r.mi_jobs) must be a vector, " *
              "got $(summary(jobs))")
    eltype(jobs) <: Integer && eltype(jobs) !== Bool ||
        _fail(r.label, "mi() Jobs column $(r.mi_jobs) must hold integers, " *
              "got $(eltype(jobs))")
    o = length(jobs)
    o >= 1 || _fail(r.label,
        "mi() Jobs column $(r.mi_jobs) is empty (at least one observed " *
        "row is required)")
    n = _response_rows(plan, r)
    all(j -> 1 <= j <= n, jobs) ||
        _fail(r.label, "mi() Jobs column $(r.mi_jobs) must index " *
              "1:n_obs ($n)")
    length(unique(jobs)) == o ||
        _fail(r.label, "mi() Jobs column $(r.mi_jobs) must not repeat " *
              "rows (a repeated row would double-count its likelihood)")
    issorted(jobs) ||
        _fail(r.label, "mi() Jobs column $(r.mi_jobs) must ascend " *
              "(the emitter crosses findall order)")
    for name in _mi_packed_columns(r)
        yobs = _vector_column(plan.columns, name, r.label, "mi() response")
        length(yobs) == o ||
            _fail(r.label, "mi() response $name has $(length(yobs)) " *
                  "rows but Jobs selects $o (every outcome must align with Jobs exactly)")
    end
    return nothing
end

function _validate_responses(plan::StructuralPlan)
    # A program may contain only priors, or have every density removed by pins.
    rlabels = [r.label for r in plan.responses]
    length(unique(rlabels)) == length(rlabels) ||
        _fail(:plan, "duplicate response labels")
    for r in plan.responses
        _validate_response_range_expr(r)
        r.label in RESERVED_NODES && _fail(
            r.label,
            "response label collides with a canonical node",
        )
    end
    scan_states = Set{Symbol}(st for s in plan.scans for st in s.states)
    used_predictors = Set{Symbol}()
    for r in plan.responses
        r.threshold_effects === nothing || r.family === OrdinalFam ||
            _fail(r.label, "only Ordinal takes threshold_effects")
        r.logit_slices === nothing || r.family === CategoricalLogitFam ||
            _fail(r.label, "only CategoricalLogit takes logit_slices")
        r.joint_outcomes === nothing || r.family === MvNormalCholeskyFam ||
            _fail(r.label, "only joint MvNormalCholesky takes joint_outcomes")
        r.factor_kind === nothing || r.family === MvNormalCholeskyFam ||
            _fail(r.label, "only joint MvNormalCholesky takes factor_kind")
        _validate_mi_structure(r, plan)
        # A joint correlated-outcomes response over a matrix of means reads
        # the mean matrix whole, by name (no PredictorSpec, width resolved at bind).
        if _joint_matrix_means(r)
            _validate_joint_response(r, plan, used_predictors)
            _validate_scale(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            _validate_evidence_structure(r, plan)
            continue
        end
        # A CategoricalLogit over the slices of one logit matrix reads the
        # matrix whole, by name: it has no
        # PredictorSpec, and its K is the slice length + 1 at run time.
        if _categorical_logit_slices(r)
            _validate_categorical_slices_response(r, plan)
            _validate_scale(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            _validate_evidence_structure(r, plan)
            continue
        end
        # A mixture response validates whole (dedicated component slots;
        # the anchor is polymorphic, so this branch leads the scan-state
        # and plate-param checks below).
        if r.family === MixtureFam
            _validate_mixture_response(r, plan, used_predictors)
            _validate_evidence_structure(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            continue
        end
        # A scale predictor feeds a slot exactly like a location predictor,
        # so it counts toward the unused-predictor check below. A
        # predictor-fed nu or ZIP zi counts the same way.
        r.scale isa ScalePredictorRef &&
            push!(used_predictors, r.scale.predictor)
        r.nu isa ScalePredictorRef &&
            push!(used_predictors, r.nu.predictor)
        r.zi isa ScalePredictorRef &&
            push!(used_predictors, r.zi.predictor)
        if _location_scale_law(r.family) !== nothing
            for name in r.extra_predictors
                name in scan_states || _is_plate_param(plan, name) ||
                    any(p -> p.name === name, plan.predictors) ||
                    _fail(r.label, "unknown constructor argument predictor $name")
                push!(used_predictors, name)
            end
        end
        # A scan-state latent vector location: the mean is the carried state
        # directly (no linear predictor), with the response's ordinary family/link.
        if r.predictor in scan_states
            _validate_scale(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            _validate_evidence_structure(r, plan)
            _validate_leveled_fields(r, plan, used_predictors)
            continue
        end
        # A per-cell latent feeds the ordinary scalar-family location path.
        if _is_plate_param(plan, r.predictor)
            _location_scale_law(r.family) !== nothing ||
                any(t -> t[1] === r.family && t[2] === r.link, ADMITTED_TRIPLES) ||
                _fail(r.label, "plate location family/link $(r.family)/$(r.link) has no scalar observation emitter")
            _validate_scale(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            _validate_evidence_structure(r, plan)
            _validate_leveled_fields(r, plan, used_predictors)
            continue
        end
        # A bare sampled-parameter location (constrained-scale, no link
        # inversion — the mixture bare-mean slots, single-family form):
        # Bernoulli/Binomial-logit and Poisson-log over a scalar
        # parameter. Evidence stays fail-closed (the cdf arms are
        # link-space); weights/range ride the generic machinery.
        # Prob-space families skip this gate — they carry their own
        # location validation in the dedicated arms below.
        if any(p -> p.name === r.predictor, plan.parameters) &&
                r.family !== BinomialProbFam &&
                r.family !== ZeroInflatedBinomialFam
            ((r.family === BernoulliLogitFam ||
                r.family === BinomialLogitFam) &&
                r.link === LogitLink) ||
                (r.family === PoissonLogFam && r.link === LogLink) ||
                _fail(r.label,
                "a sampled-parameter response location ($(r.predictor)) is " *
                "Bernoulli/Binomial-logit or Poisson-log only in v1 " *
                "(got $(r.family)/$(r.link))")
            _validate_scale(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            _validate_evidence_structure(r, plan)
            _validate_unleveled_fields(r)
            continue
        end
        # A simplex-vector location (no linear predictor — the scan-state
        # precedent): Multinomial/Categorical name their shared-simplex
        # vector parameter in `predictor`.
        if _is_simplex_family(r.family)
            _validate_simplex_response(r, plan)
            _validate_scale(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            _validate_evidence_structure(r, plan)
            continue
        end
        # A prob-space Binomial location (no linear predictor — the
        # simplex precedent): the location names a Beta-sampled scalar
        # parameter in `predictor`.
        if r.family === BinomialProbFam
            _validate_binomial_prob_response(r, plan)
            any(p -> p.name === r.predictor, plan.predictors) &&
                push!(used_predictors, r.predictor)
            _validate_scale(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            _validate_evidence_structure(r, plan)
            _validate_unleveled_fields(r)
            continue
        end
        # A zero-inflated prob-space Binomial location (the BinomialProb
        # precedent plus zi): the location names a Beta-sampled scalar
        # parameter in `predictor`.
        if r.family === ZeroInflatedBinomialFam &&
                any(p -> p.name === r.predictor, plan.parameters)
            _validate_zib_response(r, plan)
            any(p -> p.name === r.predictor, plan.predictors) &&
                push!(used_predictors, r.predictor)
            _validate_scale(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            _validate_evidence_structure(r, plan)
            _validate_unleveled_fields(r)
            continue
        end
        # A joint correlated-outcomes response (K outcomes, K mean
        # predictors, one LKJ factor): validated whole, skipping the
        # single-predictor triple.
        if r.family === MvNormalCholeskyFam
            _validate_joint_response(r, plan, used_predictors)
            _validate_scale(r, plan)
            _validate_nu(r, plan)
            _validate_zi(r, plan)
            _validate_interval(r, plan)
            _validate_evidence_structure(r, plan)
            continue
        end
        idx = findfirst(p -> p.name === r.predictor, plan.predictors)
        idx === nothing &&
            _fail(r.label, "response addresses unknown predictor $(r.predictor)")
        push!(used_predictors, r.predictor)
        pred = plan.predictors[idx]
        _location_scale_law(r.family) !== nothing ||
            (r.family, r.link, pred.link) in ADMITTED_TRIPLES || _fail(
            r.label,
            "link triple ($(r.family), $(r.link), $(pred.link)) not admitted " *
            "(admitted: Gaussian/identity, Bernoulli-logit/probit/cloglog, " *
            "Poisson-log, Binomial-logit/probit/cloglog, NB2-log, Gamma-log, " *
            "Beta-logit, Categorical-logit, Ordered-logit, Ordinal spellings, " *
            "Student-identity, Hurdle-Poisson-log, ZIP-log, " *
            "InverseGaussian-log, BetaBinomial2-logit, VonMises-identity, " *
            "Exponential-log, LogNormal-identity)",
        )
        _validate_scale(r, plan)
        _validate_nu(r, plan)
        _validate_zi(r, plan)
        _validate_interval(r, plan)
        _validate_evidence_structure(r, plan)
        _validate_leveled_fields(r, plan, used_predictors)
        if r.range isa UnitRange
            (r.mi_jobs === nothing ? first(r.range) == 1 : first(r.range) >= 1) ||
                _fail(r.label, "response range must use valid one-based indices")
            length(r.range) >= 1 || _fail(r.label,
                "response range $(r.range) is empty")
        end
    end
    # Composed sub-predictors are used by their composed predictor (the
    # tree references them, not any response slot).
    for pred in plan.predictors
        for t in pred.terms
            t.kind === ComposedTerm || continue
            union!(used_predictors, t.options.subs)
        end
    end
    for pred in plan.predictors
        pred.name in used_predictors ||
            _fail(pred.label, "predictor $(pred.name) unused by any " *
                  "response")
    end
    return nothing
end

function _validate_response_data(plan::StructuralPlan)
    for r in plan.responses
        if _cell_broadcast_response(plan, r)
            _validate_cell_broadcast_data(plan, r)
        else
            _validate_response_data(r, plan)
        end
    end
    return nothing
end

function _validate_response_data(r::LikelihoodSpec, plan::StructuralPlan;
        cell::Bool = false)
    if _plain_gaussian_constructor(r) && haskey(plan.columns, r.response) &&
            _supplied(plan.columns[r.response])
        constructor = _gaussian_constructor_axes(plan, r; cell)
        observed = r.range isa Expr ? _selected_response_column(plan, r) : plan.columns[r.response]
        if constructor !== nothing
            try
                Base.Broadcast.broadcast_shape(axes(observed), constructor)
            catch e
                e isa DimensionMismatch || rethrow()
                _fail(r.label, "Gaussian constructor does not broadcast with the selected response: " *
                    sprint(showerror, e))
            end
            # The RHS is evaluated before broadcasting observations. An empty
            # constructor broadcast calls no Normal; an empty response alone
            # does not suppress the constructor's fixed argument checks.
            any(isempty, constructor) && return nothing
        elseif isempty(observed)
            # An opaque/live argument may itself be empty. Do not invent its
            # axes from its dependencies or from the observation domain.
            # This is not a runtime constructor check: sampled-invalid and
            # opaque argument domains retain their existing runtime behavior.
            return nothing
        end
    end
    if r.family === MixtureFam && r.mixture_weights isa Symbol &&
            !any(p -> p.name === r.mixture_weights, plan.vector_parameters)
        w = r.mixture_weights
        haskey(plan.columns, w) || _fail(r.label, "mixture weights $w are not bound")
        _validate_mixture_weights(r, plan.columns[w], _mixture_component_count(r))
    elseif r.family === MixtureFam && r.mixture_weights isa MixtureWeightValue
        w = r.mixture_weights.name
        if _holds_bound_value(plan, plan.columns, w) ||
                _reads_data_only(plan, w, _all_name_set(plan), Set{Symbol}())
            value = _bound_data_value(plan, w, r.label, "mixture weights")
            _validate_mixture_weights(r, value, _mixture_component_count(r))
        end
    elseif r.family === MixtureFam && r.mixture_weights isa MixtureWeightRows
        w = r.mixture_weights.name
        if haskey(plan.columns, w)
            for row in plan.columns[w]
                _validate_mixture_weights(r, row, _mixture_component_count(r))
            end
        end
    end
    _validate_mi_data(r, plan)
    _validate_response_column(r, plan)
    r.family === MvNormalCholeskyFam && _validate_joint_response_data(r, plan)
    _validate_scale_data(r, plan)
    _validate_auxiliary_data(r, plan, r.nu, :nu)
    _validate_auxiliary_data(r, plan, r.zi, :zi)
    _validate_weights(r, plan)
    _validate_trials(r, plan)
    _validate_evidence_data(r, plan)
    _validate_ordinal_data(r, plan)
    return nothing
end

# A response value holding one array per index (`y = [[0.7, 0.3], [1.4]]`).
_holds_arrays(col) = col isa AbstractArray && !(eltype(col) <: Number) &&
    (isempty(col) ? eltype(col) <: AbstractArray : all(x -> x isa AbstractArray, col))
# An absent value has no elements to read (a frozen `Vector{String}` input):
# its element type alone says.
_holds_arrays(col::_AbsentArray) = eltype(col) <: AbstractArray

# A subject's dotted observation may broadcast over readings or act on a
# scalar. Concrete column types distinguish those cases even for empty plates.
function _nested_array_entries(groups)
    entry = eltype(eltype(groups))
    entry <: AbstractArray && return true
    entry <: Number && return false
    return any(group -> !isempty(group) && _holds_arrays(group), groups)
end

# Data a cell-broadcast response reads per index hold that index's array.
_cell_broadcast_operand(plan::StructuralPlan, c::Symbol) =
    _holds_arrays(get(plan.columns, c, nothing)) &&
        any(((y, reads),) -> c in reads && _holds_arrays(get(plan.columns, y, nothing)),
            plan.cell_broadcasts)
_array_entries(col) = isempty(col) || all(isempty, col) ?
    eltype(eltype(col))[] : identity.(collect(Iterators.flatten(col)))
# Arrays of one concrete element type: the same entries, filled in one pass.
function _array_entries(col::Vector{<:AbstractArray{T}}) where {T}
    isconcretetype(T) || return invoke(_array_entries, Tuple{Any}, col)
    out = Vector{T}(undef, sum(length, col; init = 0))
    i = 0
    for a in col, x in a
        out[i += 1] = x
    end
    return out
end
_array_entries(col::_AbsentCells{A}) where {A} =
    _AbsentArray{eltype(A),1}(col.name, (sum(prod, col.cells; init = 0),))

"""A dotted `@plate` cell (`y[i] .~ D.(…)`) whose bound response holds one
array per index: each cell broadcasts over its own index's entries."""
_cell_broadcast_response(plan::StructuralPlan, r::LikelihoodSpec) =
    _cell_broadcast_observation(plan, r.response)
_group_thresholds(plan, r) = r.thresholds isa Symbol &&
    _cell_broadcast_response(plan, r) && r.thresholds in plan.cell_broadcasts[r.response]

"""Threshold vectors the model computes from sampled values (a definition, a
cell's per-index value or one value per observation), rather than a declared
vector parameter or bound data. Their length, and so the response's support,
is read when the model runs: binding has no value to check."""
function _computed_thresholds(plan, r::LikelihoodSpec)
    _is_ordered_family(r.family) && r.thresholds !== nothing || return false
    name = _threshold_name(r.thresholds)
    any(p -> p.name === name, plan.vector_parameters) && return false
    return !_reads_data_only(plan, name, _all_name_set(plan), Set{Symbol}())
end
_cell_broadcast_observation(plan::StructuralPlan, name::Symbol) =
    haskey(plan.cell_broadcasts, name)

# Observing one array per index otherwise broadcasts a univariate
# distribution over arrays, which Julia refuses: it takes no array argument.
function _refuse_array_response(r::LikelihoodSpec, plan::StructuralPlan)
    y = r.response
    y in plan.indexed_observations && _fail(r.label, "each `$y[i]` holds an " *
        "array, which a univariate distribution does not observe; broadcast " *
        "the cell over its entries, `$y[i] .~ D.(…)`, as Julia does")
    _fail(r.label, "`$y` holds one array per entry, and `$y .~ D.(…)` " *
        "broadcasts the distribution over those arrays as Julia does (a " *
        "univariate distribution takes no array argument); observe each " *
        "entry's values in a dotted `@plate` cell: `@plate for i in " *
        "eachindex($y); $y[i] .~ D.(…); end`")
end

# Validate each selected outer cell with its own Julia broadcast operands.
# Flattening the response and each operand separately loses scalar expansion:
# two scalar cells beside a shared three-element trials vector are two valid
# broadcasts, not a length-two response beside six flattened trials.
function _validate_cell_broadcast_data(plan::StructuralPlan, r::LikelihoodSpec)
    r.mi_jobs === nothing || _fail(r.label,
        "mi() missingness over a response holding arrays is not built yet")
    indices = r.range isa Expr ? _response_range_indices(plan, r) : nothing
    y = indices === nothing ? plan.columns[r.response] : _selected_response_column(plan, r)
    present = _response_observed_mask(plan, r)
    isempty(y) && return nothing
    present !== nothing && !any(present) && return nothing
    outer_columns, perindex = _cell_validation_columns(plan, r)
    for position in eachindex(y)
        present === nothing || present[position] || continue
        row = indices === nothing ? position : indices[position]
        columns = copy(outer_columns)
        for name in perindex
            name === r.response && continue
            haskey(columns, name) || continue # query-dependent cell value
            index = indices !== nothing && _selected_cell_value(plan, r, name) ? position : row
            value = columns[name]
            columns[name] = if value isa _AbsentArray
                _AbsentNumber{eltype(value)}(value.name)
            else
                try
                    value[index]
                catch e
                    e isa BoundsError || rethrow()
                    _fail(r.label, "indexed operand $name does not cover the authored response range")
                end
            end
            columns[name] = _cell_validation_value(columns[name])
        end
        cell = y isa _AbsentArray ? _AbsentArray{eltype(y),1}(y.name, (1,)) : y[position]
        columns[r.response] = _cell_validation_value(cell)
        present === nothing || (columns[_observed_mask_name(r.response)] = trues(size(columns[r.response])))
        checked = _with(r; range = nothing)
        if _group_thresholds(plan, r) && !_computed_thresholds(plan, r)
            columns[r.thresholds] = fill(columns[r.thresholds], size(columns[r.response]))
            checked = _with(checked; thresholds = ThresholdRows(r.thresholds))
        end
        # The narrowed structure is the same at every index and in every
        # binding of this lowering: interned, as binding interns the fields it
        # rebuilds, the analyses keyed by it are computed once instead of
        # adding entries per index on every binding until the cache starts
        # over. Its columns are this index's alone, so axes recorded for them
        # would never be read again.
        current = _with(plan; columns = Dict{Symbol,ColumnData}(columns),
            responses = _interned(plan, :responses, [checked]),
            indexed_observations = _interned_names(plan, :indexed_observations,
                setdiff(plan.indexed_observations, (r.response,))))
        _without_data_facts(_validate_response_cell, plan, r, checked, current, cell)
    end
    return nothing
end

# One index of a response holding arrays, on the plan narrowed to it.
function _validate_response_cell(plan::StructuralPlan, r::LikelihoodSpec,
        checked::LikelihoodSpec, current::StructuralPlan, cell)
    r.response in plan.nested_broadcasts && _holds_arrays(current.columns[r.response]) &&
        return _validate_cell_broadcast_data(current, checked)
    _supplied(cell) && any(ismissing, cell) && _fail(r.label,
        "missing entries inside the arrays of `$(r.response)` are not built yet; drop them from their array")
    # Fixed actual argument values determine known broadcast axes.
    # A raw dependency of a reduction is not itself an operand;
    # unknown/query-dependent arguments keep their runtime checks.
    domain = _cell_argument_domain(current, checked)
    (_plain_gaussian_constructor(checked) || !any(isempty, domain)) &&
        _validate_response_data(checked, current; cell = true)
    return nothing
end

# Resolve fixed per-index producers before narrowing any input to one cell.
# Their retained plate reads the original iterator and shared values; running
# it in the narrowed scope would confuse outer positions with inner entries.
# The usual definition evaluator retains missing-observation guards and caches
# each producer once. Query-dependent producers keep their runtime checks.
function _cell_validation_columns(plan::StructuralPlan, r::LikelihoodSpec)
    columns = copy(plan.columns)
    perindex = Set(plan.cell_broadcasts[r.response])
    exprs, vector_defs = _definition_exprs(plan)
    for name in plan.cell_broadcasts[r.response]
        p = findfirst(p -> p.name === name, plan.predictors)
        p === nothing && continue
        terms = plan.predictors[p].terms
        length(terms) == 1 && only(terms).kind === OffsetTerm || continue
        source = only(only(terms).columns)
        # Location extraction may name a predictor over the selected producer
        # instead of leaving the producer's own name in the cell metadata.
        _selected_plate_indices(get(exprs, source, nothing)) === nothing ||
            push!(perindex, source)
    end
    names = _all_name_set(plan)
    absent = _absent_definition_sources(plan, columns)
    lookup = _definition_lookup(plan, columns, exprs, vector_defs)
    for name in perindex
        name === r.response && continue
        haskey(columns, name) && continue
        haskey(exprs, name) || continue
        _reads_data_only(plan, name, names, Set{Symbol}()) || continue
        haskey(absent, name) && !_holds_bound_value(plan, columns, name) && continue
        columns[name] = try
            lookup(name)
        catch e
            e isa ContractValidationError && rethrow()
            _fail(r.label, "cell argument $(_slot_value_label(plan, name)) failed in Julia: " *
                sprint(showerror, e))
        end
    end
    return columns, perindex
end

_cell_validation_value(value) = value
_cell_validation_value(value::Number) = [value]
_cell_validation_value(value::_AbsentNumber{T}) where {T} =
    _AbsentArray{T,1}(value.name, (1,))

# This proof concerns only the two numeric ports of an ordinary Normal.
# A wrapper, joint law or mixture can evaluate a different constructor spine.
_plain_gaussian_constructor(r::LikelihoodSpec) =
    r.family === GaussianFam && r.link === IdentityLink &&
    r.evidence.kind === :none && r.weights === nothing && r.mi_jobs === nothing

function _gaussian_constructor_axes(plan::StructuralPlan, r::LikelihoodSpec;
        cell::Bool)
    return try
        location = _gaussian_argument_axes(plan, r.predictor; cell)
        scale = _gaussian_argument_axes(plan, r.scale; cell)
        (location === nothing || scale === nothing) && return nothing
        Base.Broadcast.broadcast_shape(location, scale)
    catch e
        e isa DimensionMismatch || rethrow()
        _fail(r.label, "Gaussian constructor arguments do not broadcast: " * sprint(showerror, e))
    end
end

_gaussian_argument_axes(plan, value::Real; cell::Bool) = _supplied(value) ? () : nothing
_gaussian_argument_axes(plan, value::ScalePredictorRef; cell::Bool) =
    _gaussian_argument_axes(plan, value.predictor; cell)
function _gaussian_argument_axes(plan, value::Symbol; cell::Bool)
    if haskey(plan.columns, value)
        bound = plan.columns[value]
        return _supplied(bound) ? axes(bound) : nothing
    end
    p = findfirst(p -> p.name === value, plan.predictors)
    if p !== nothing
        pred = plan.predictors[p]
        _scalar_valued_predictor(plan, pred) && return ()
        domain = ()
        for term in pred.terms
            shape = if term.kind === InterceptTerm
                ()
            elseif term.kind === OffsetTerm
                _gaussian_argument_axes(plan, only(term.columns); cell)
            elseif term.kind === ComposedTerm && !cell && isempty(term.options.subs)
                _gaussian_composition_axes(plan, pred, term)
            else
                nothing
            end
            shape === nothing && return nothing
            domain = Base.Broadcast.broadcast_shape(domain, shape)
        end
        return domain
    end
    # One read of the value's axes decides both a proven scalar
    # (`_proven_scalar`) and an array's domain.
    dims = _value_axes(plan, value; data_axes = true)
    dims == Any[] && !_reads_rank0_data(plan, value) && return ()
    # An unmaterialized selected producer has its OUTER plate's axes in the
    # metadata. Those do not prove the shape of its current cell's result.
    cell && return nothing
    return _gaussian_dims_axes(dims)
end
_gaussian_argument_axes(plan, value; cell::Bool) = nothing

_gaussian_expression_axes(plan, ex) =
    _gaussian_dims_axes(_value_axes(plan, ex; data_axes = true))

function _gaussian_dims_axes(dims)
    dims === nothing && return nothing
    all(d -> d isa Int, dims) || return nothing
    return Tuple(Base.OneTo(d) for d in dims)
end

# A composition's axes, once per structure and per value of the data facts
# they follow from (`_data_facts`). Its rewritten expression is the first of
# those facts: the rewrite reads which of its arguments this binding supplies.
function _gaussian_composition_axes(plan::StructuralPlan, pred::PredictorSpec, term::TermSpec)
    position = findfirst(t -> t === term, pred.terms)
    return _data_facts(plan, (:gaussian_composition_axes, pred.name, position)) do
        _gaussian_expression_axes(plan, _data_fact(plan, (:composed_expr, pred.name, position)) do plan
            _composed_expr(plan, pred, term)
        end)
    end
end

function _cell_argument_domain(plan::StructuralPlan, r::LikelihoodSpec)
    domain = axes(plan.columns[r.response])
    for name in _indexed_row_operands(r, plan)
        argument = name
        value = get(plan.columns, name, nothing)
        if value === nothing && any(p -> p.name === name, plan.predictors)
            value = _fixed_predictor_value(r, plan, ScalePredictorRef(name, IdentityLink))
            terms = _predictor(plan, name).terms
            length(terms) == 1 && only(terms).kind === OffsetTerm &&
                (argument = only(only(terms).columns))
        end
        (value === nothing || !_supplied(value)) && continue
        domain = try
            Base.Broadcast.broadcast_shape(domain, axes(value))
        catch e
            e isa DimensionMismatch || rethrow()
            _fail(r.label, "`$argument` does not broadcast with the response cell: " * sprint(showerror, e))
        end
    end
    return domain
end

function _validate_response_column(r::LikelihoodSpec, plan::StructuralPlan)
    if _is_derived(plan, r.response) && !haskey(plan.columns, r.response)
        _fail(r.label, "response $(r.response) is a derived column with " *
            "no bound values — bind_data materializes derived responses, " *
            "so a hand-built plan must include the column")
    end
    haskey(plan.columns, r.response) ||
        _fail(r.label, "response column $(r.response) missing")
    if r.range isa UnitRange
        n = _response_rows(plan, r)
        (r.mi_jobs === nothing ? last(r.range) == n : last(r.range) <= n) ||
            _fail(r.label, "response range $(r.range) is incompatible with $n rows")
    end
    col = r.range isa Expr ? _selected_response_column(plan, r) :
        _observation_column(plan.columns, r.response, r.label, "response")
    _supplied(col) || return nothing
    mask = _response_observed_mask(plan, r)
    mask === nothing || (col = col[mask])
    _holds_arrays(col) && _refuse_array_response(r, plan)
    if r.evidence.kind in (:interval_censored, :censored) ||
            (r.evidence.kind === :truncated && _evidence_discrete(r.family))
        # Interval endpoints need not lie in the underlying support. A clamp
        # atom can likewise lie outside that support, or between integers.
        eltype(col) <: Real && all(isfinite, col) ||
            _fail(r.label, "evidence observations must be finite numerics")
        return nothing
    end
    if _is_bernoulli_family(r.family)
        eltype(col) === Bool && return nothing
        eltype(col) <: Integer && all(x -> x == 0 || x == 1, col) && return nothing
        return _fail(r.label, "Bernoulli response must be Bool or 0/1 integers")
    elseif r.family === PoissonLogFam
        eltype(col) <: Integer && all(>=(0), col) && return nothing
        return _fail(r.label, "Poisson response must be non-negative integers")
    elseif _is_binomial_family(r.family)
        _is_count_column(col) && return nothing
        what = r.family === BetaBinomial2Fam ? "BetaBinomial2" :
            r.family === ZeroInflatedBinomialFam ? "ZeroInflatedBinomial" : "Binomial"
        return _fail(r.label, "$what response must be non-negative integers")
    elseif r.family === NegativeBinomial2Fam
        _is_count_column(col) && return nothing
        return _fail(r.label, "NB2 response must be non-negative integers")
    elseif r.family === NegativeBinomialFam
        _is_count_column(col) && return nothing
        return _fail(r.label, "NB1 response must be non-negative integers")
    elseif r.family === HurdlePoissonFam
        _is_count_column(col) && return nothing
        return _fail(r.label, "Hurdle response must be non-negative integers")
    elseif r.family === ZeroInflatedPoissonFam
        _is_count_column(col) && return nothing
        return _fail(r.label, "ZIP response must be non-negative integers")
    elseif r.family === InverseGaussianFam
        # Strictly positive: the Wald kernel guards y > 0 (SB
        # `brm_inverse_gaussian_lpdf` returns -inf at y ≤ 0) — fail closed
        # instead of flowing a wrong value.
        (eltype(col) <: Real && all(>(0), col)) ||
            _fail(r.label, "InverseGaussian response must be strictly positive numerics")
        return nothing
    elseif r.family === ExponentialLogFam
        # Non-negative (0 is valid: Exponential(μ) logpdf at 0 is finite):
        # the exponential kernel guards y >= 0 (SB `exponential_lpdf`
        # returns -inf at y < 0) — fail closed instead of flowing a
        # wrong value. Bool values have their ordinary numeric meaning.
        (eltype(col) <: Real && all(>=(0), col)) ||
            _fail(r.label, "Exponential response must be non-negative numerics")
        return nothing
    elseif r.family === WeibullFam || r.family === WeibullValueFam
        # Strictly positive: the Weibull kernel guards y > 0 (Stan
        # `weibull_lpdf` rejects y < 0 and returns -inf at y = 0 for
        # k < 1) — fail closed instead of flowing a wrong value.
        (eltype(col) <: Real && all(>(0), col)) ||
            _fail(r.label, "Weibull response must be strictly positive numerics")
        return nothing
    elseif r.family === VonMisesFam
        # Finite numeric angles; a circular
        # response additionally honors the half-open principal interval
        # (SB `brm_von_mises_lpdf` returns -inf at y < lo / y >= hi) —
        # fail closed instead of flowing a wrong value. The exact
        # moving support [mu - pi, mu + pi] reads live mu, so only the
        # kernel guards it.
        (eltype(col) <: Real && all(isfinite, col)) ||
            _fail(r.label, "VonMises response must be finite numerics")
        if r.interval !== nothing && all(a -> a isa Real, r.interval)
            lo, hi = r.interval
            all(y -> lo <= y < hi, col) ||
                _fail(r.label, "CircularVonMises response must lie in " *
                    "[$(lo), $(hi))")
        end
        return nothing
    elseif r.family === LogNormalFam
        # Strictly positive:
        # the lognormal kernel guards y > 0 (Stan `lognormal_lpdf`
        # returns -inf at y ≤ 0) — fail closed instead of flowing a
        # wrong value.
        (eltype(col) <: Real && all(>(0), col)) ||
            _fail(r.label, "LogNormal response must be strictly positive numerics")
        return nothing
    elseif _location_scale_law(r.family) !== nothing
        eltype(col) <: Real ||
            _fail(r.label, "$(r.family) response must be numeric")
        return nothing
    elseif r.family === GammaLogFam || r.family === GammaValueFam
        # Strictly positive: the gamma kernel guards x > 0, and at exactly
        # 0 it is wrong for shape ≤ 1 (says -Inf; truth is finite/+Inf) —
        # fail closed instead of flowing a wrong value.
        (eltype(col) <: Real && all(>(0), col)) ||
            _fail(r.label, "Gamma response must be strictly positive numerics")
        return nothing
    elseif r.family === BetaLogitFam || r.family === BetaShapeFam
        # Strictly inside (0, 1): the beta kernel guards 0 < x < 1, and at
        # exactly 0/1 it is wrong for shapes ≤ 1 (says -Inf; truth is
        # finite/+Inf) — fail closed instead of flowing a wrong value.
        (eltype(col) <: Real && all(x -> 0 < x < 1, col)) ||
            _fail(r.label, "Beta response must be numerics strictly inside (0, 1)")
        return nothing
    elseif r.family === CategoricalLogitFam || _is_ordered_family(r.family) ||
            r.family === CategoricalFam
        # The law states its support 1..K: ordinal cutpoints, the
        # CategoricalLogit locations plus the reference, a Categorical's
        # probability vector. Each observation's density is defined for any
        # code in it (Stan's `categorical_logit`, `categorical` and
        # `ordered_logistic` accept such data), so observed categories need
        # not exhaust that support, as a replay design holding one class
        # shows. A K read from the observations instead already required
        # every code 1..K in `_infer_response_levels`. K=1 is uniform
        # (a zero-information likelihood, SB's one-emission rule) — except
        # CategoricalLogit, whose structural K needs ≥1 non-reference
        # predictor (a single-level categorical is degenerate and stays
        # inexpressible).
        (eltype(col) <: Integer && eltype(col) !== Bool) ||
            return _fail(r.label, "a leveled response must hold integers 1..K")
        # Over logit slices K is the slice length + 1 when the model runs,
        # and a class without observations still has its logit. An
        # observation beyond its slice is outside the law's support.
        if _categorical_logit_slices(r)
            all(>=(1), col) || return _fail(r.label,
                "a categorical response must hold integers 1..K (K = the " *
                "logit slice length + 1)")
            return nothing
        end
        # Thresholds the model computes have their length when it runs; an
        # observation beyond them is outside the law's support there.
        if _computed_thresholds(plan, r)
            all(>=(1), col) || return _fail(r.label, "an ordinal response " *
                "must hold integers 1..K (K = the threshold vector's length + 1)")
            return nothing
        end
        K = r.n_levels
        K === nothing && return _fail(r.label,
            "internal: leveled n_levels unresolved at bind")
        all(x -> 1 <= x <= K, col) ||
            return _fail(r.label, "leveled response must hold integers " *
                "1..$K (recoded levels)")
        if r.thresholds isa ThresholdRows
            cuts = _response_slot_column(plan, r, r.thresholds.name, "threshold vectors")
            all(broadcast((y, c) -> y <= length(c) + 1, col, cuts)) ||
                _fail(r.label, "each ordinal observation must lie in its " *
                    "threshold vector's support 1..length(cuts)+1")
        end
        return nothing
    elseif r.family === MultinomialFam
        # The count matrix crosses as K raw columns (lead + tail), each a
        # non-negative integer column; row sums meet trials in
        # `_validate_trials`.
        for c in [r.response; r.count_columns...]
            _is_derived(plan, c) && return _fail(r.label,
                "count column $c is derived — slice-2 binds count columns " *
                "raw (derived counts need shape metadata — planned)")
            haskey(plan.columns, c) ||
                return _fail(r.label, "count column $c missing")
            countcol = _vector_column(plan.columns, c, r.label, "count column")
            _is_count_column(countcol) ||
                return _fail(r.label, "count column $c must hold " *
                    "non-negative integers")
        end
        return nothing
    elseif r.family === MixtureFam
        return _validate_mixture_response_column(r, plan, col)
    elseif r.family === MvNormalCholeskyFam
        if _joint_matrix_outcomes(r)
            _is_derived(plan, r.response) && return _fail(r.label,
                "joint outcome $(r.response) is derived — joint outcomes bind raw " *
                "(derived outcomes need shape metadata — planned)")
            haskey(plan.columns, r.response) ||
                return _fail(r.label, "joint outcome matrix $(r.response) missing")
            mat = plan.columns[r.response]
            mat isa AbstractMatrix || return _fail(r.label,
                "joint outcome $(r.response) must be a matrix, got $(summary(mat))")
            eltype(mat) <: Real || return _fail(r.label,
                "joint outcome $(r.response) must be numeric")
            size(mat, 2) >= 1 || return _fail(r.label,
                "joint outcome $(r.response) must have at least 1 column")
            K_pred = _joint_structural_width(r)
            if K_pred !== nothing && size(mat, 2) != K_pred
                return _fail(r.label,
                    "joint outcome matrix $(r.response) has $(size(mat, 2)) columns, " *
                    "which disagrees with the $K_pred joint mean columns")
            end
            return nothing
        end
        # The joint outcomes cross as K raw numeric columns (lead + tail),
        # row-aligned by the uniform-`n_obs` rule (SB packs complete aligned
        # rows emitter-side; missingness fails closed in `_validate_columns`).
        for c in [r.response; r.extra_responses...]
            _is_derived(plan, c) && return _fail(r.label,
                "joint outcome $c is derived — joint outcomes bind raw " *
                "(derived outcomes need shape metadata — planned)")
            haskey(plan.columns, c) ||
                return _fail(r.label, "joint outcome column $c missing")
            outcol = _vector_column(plan.columns, c, r.label, "joint outcome")
            eltype(outcol) <: Real ||
                return _fail(r.label, "joint outcome $c must be numeric")
        end
        return nothing
    else
        return _fail(r.label, "response family $(r.family) has no column rule")
    end
end

# Bind-time size check for a joint MvNormalCholesky response: data-sized factor
# dimensions (`L_scales[1:K]`, `LKJCholesky(K, eta)`) and matrix outcome width
# (`size(Y, 2)`) must all agree on one positive width K.
function _validate_joint_response_data(r::LikelihoodSpec, plan::StructuralPlan)
    ap = _joint_factor_arrays(r, plan)
    ap === nothing && return nothing
    sp, cp = ap
    cdims = _array_dims(plan, cp)
    length(cdims) == 2 && cdims[1] == cdims[2] && cdims[1] >= 1 || _fail(r.label,
        "joint correlation $(cp.name) must resolve to a positive square K×K factor, " *
        "got size $(tuple(cdims...))")
    K_corr = cdims[1]
    K_scale = nothing
    if sp isa ArrayParameter
        sdims = _array_dims(plan, sp)
        length(sdims) == 1 && sdims[1] >= 1 || _fail(r.label,
            "joint scale vector $(sp.name) must resolve to a positive length, " *
            "got size $(tuple(sdims...))")
        K_scale = sdims[1]
        K_scale == K_corr || _fail(r.label,
            "joint scale vector $(sp.name) has size $K_scale, which disagrees " *
            "with joint correlation $(cp.name) size $K_corr")
    end
    K_obs = _joint_structural_width(r)
    if K_obs === nothing && haskey(plan.columns, r.response) &&
            _supplied(plan.columns[r.response]) && plan.columns[r.response] isa AbstractMatrix
        K_obs = size(plan.columns[r.response], 2)
    end
    if K_obs !== nothing
        K_corr == K_obs || _fail(r.label,
            "joint correlation $(cp.name) has size $(K_corr)×$(K_corr), " *
            "which disagrees with the $K_obs joint outcomes")
        K_scale !== nothing && K_scale != K_obs && _fail(r.label,
            "joint scale vector $(sp.name) has size $K_scale, " *
            "which disagrees with the $K_obs joint outcomes")
    end
    return nothing
end

# Mixture response column: the single-family column rule of the shared
# component family (same-family mixtures share one support — SB's rule).
function _validate_mixture_response_column(r::LikelihoodSpec,
        plan::StructuralPlan, col::AbstractVector)
    if !isempty(r.mixture_components)
        eltype(col) <: Real || _fail(r.label, "mixture response must be numeric")
        return nothing
    end
    f = r.mixture_family
    if f === BernoulliLogitFam
        eltype(col) === Bool && return nothing
        eltype(col) <: Integer && all(x -> x == 0 || x == 1, col) && return nothing
        return _fail(r.label,
            "mixture response must be Bool or 0/1 integers (Bernoulli components)")
    elseif f === PoissonLogFam
        eltype(col) <: Integer && all(>=(0), col) && return nothing
        return _fail(r.label,
            "mixture response must be non-negative integers (Poisson components)")
    elseif f === BinomialLogitFam
        _is_count_column(col) && return nothing
        return _fail(r.label,
            "mixture response must be non-negative integers (Binomial components)")
    elseif f === NegativeBinomial2Fam
        _is_count_column(col) && return nothing
        return _fail(r.label,
            "mixture response must be non-negative integers (NB2 components)")
    elseif f === GaussianFam
        eltype(col) <: Real ||
            _fail(r.label,
                "mixture response must be numeric (Gaussian components)")
        return nothing
    elseif f === GammaLogFam
        (eltype(col) <: Real && all(>(0), col)) ||
            _fail(r.label,
                "mixture response must be strictly positive numerics (Gamma components)")
        return nothing
    elseif f === BetaLogitFam
        (eltype(col) <: Real && all(x -> 0 < x < 1, col)) ||
            _fail(r.label,
                "mixture response must be numerics strictly inside (0, 1) (Beta components)")
        return nothing
    end
    return _fail(r.label, "mixture over $f has no column rule")
end

# Integer column, all non-negative. Bool is an Integer with values zero/one.
_is_count_column(col) =
    eltype(col) <: Integer && all(>=(0), col)

# Bernoulli spans three link variants (logit + slice-2 probit/cloglog);
# Binomial spans those three plus prob-space (BinomialProbFam, a
# Beta-sampled probability, no link) plus zero-inflated prob-space
# (ZeroInflatedBinomialFam, a Beta-sampled probability + zi, no link);
# response/trials rules are link-independent. BetaBinomial2 shares the
# Binomial trials rule (trials required, y ≤ n).
_is_bernoulli_family(f) =
    f === BernoulliLogitFam || f === BernoulliProbitFam || f === BernoulliCloglogFam
_is_binomial_family(f) =
    f === BinomialLogitFam || f === BinomialProbitFam || f === BinomialCloglogFam ||
    f === BinomialProbFam || f === BetaBinomial2Fam ||
    f === ZeroInflatedBinomialFam

# Scale-auxiliary requirement per family: the need string, or `nothing`
# when the family takes no scale (`_validate_scale` for single responses,
# `_validate_mixture_response` per component).
_scale_need(fam::_ResponseFamily) =
    _location_scale_law(fam) !== nothing ? "$(fam) response requires a scale" :
    fam === NegativeBinomial2Fam ? "NB2 response requires a dispersion phi" :
    fam in (GammaLogFam, GammaValueFam) ? "Gamma response requires a shape alpha" :
    fam === BetaLogitFam ? "Beta response requires a concentration kappa" :
    fam === BetaShapeFam ? "Beta response requires a second shape beta" :
    fam === HurdlePoissonFam ? "Hurdle response requires a hurdle probability p_zero" :
    fam === InverseGaussianFam ? "InverseGaussian response requires a shape lambda" :
    fam === BetaBinomial2Fam ? "BetaBinomial2 response requires a precision phi" :
    fam === VonMisesFam ? "VonMises response requires a concentration kappa" :
    fam === NegativeBinomialFam ? "NB1 response requires a success probability p" :
    fam in (WeibullFam, WeibullValueFam) ? "Weibull response requires a shape k" : nothing

function _validate_scale(r::LikelihoodSpec, plan::StructuralPlan)
    need = _scale_need(r.family)
    if need === nothing
        r.scale === nothing ||
            _fail(r.label, "this response family takes no scale auxiliary")
    else
        r.scale === nothing &&
            _fail(r.label, "$need (parameter or literal)")
    end
    return _validate_scale_use(r, plan, r.scale, "scale")
end

# One scale-slot use (a single response's `scale` or one mixture
# component's scale): literals are finite-positive, predictor refs route
# to the predictor rules (against `fam`, forbidding `forbidden`), and
# symbols defer to bind (parameter/assignment now, raw per-observation
# column at `_validate_scale_data`).
function _validate_scale_use(r::LikelihoodSpec, plan::StructuralPlan, s,
        what::AbstractString, fam::_ResponseFamily = r.family,
        forbidden::Vector{Symbol} = [r.predictor])
    s === nothing && return nothing
    if s isa Real
        if fam === HurdlePoissonFam
            (isfinite(s) && 0 <= s <= 1) ||
                _fail(r.label, "$what literal must lie in [0, 1] (a hurdle probability)")
            return nothing
        elseif fam === NegativeBinomialFam
            (isfinite(s) && 0 <= s <= 1) ||
                _fail(r.label, "$what literal must lie in [0, 1] (an NB1 success probability)")
            return nothing
        end
        (isfinite(s) && s > 0) ||
            _fail(r.label, "$what literal must be finite positive")
        return nothing
    end
    s isa ScalePredictorRef &&
        return _validate_scale_predictor_use(r, plan, s, fam, forbidden)
    # A scalar parameter/assignment scale resolves now; a per-observation scale
    # is a raw data column resolved at bind (see `_validate_scale_data`), so
    # defer an unknown symbol rather than failing structurally (mirrors how
    # per-obs weight/trials columns validate only once data is attached).
    s isa Symbol && s in _union_name_set(plan) && return nothing
    s isa Symbol && return nothing
    return _fail(r.label, "$what references unknown name $s")
end

# An auxiliary use reads the raw predictor under its own link. Several
# slots and responses may read the same predictor with different links;
# the predictor's metadata does not transform its emitted value.
function _validate_scale_predictor(r::LikelihoodSpec, plan::StructuralPlan,
        s::ScalePredictorRef)
    return _validate_scale_predictor_use(r, plan, s, r.family, [r.predictor])
end

function _validate_scale_predictor_use(r::LikelihoodSpec, plan::StructuralPlan,
        s::ScalePredictorRef, fam::_ResponseFamily,
        forbidden::Vector{Symbol}, slot::String = "scale")
    _scale_need(fam) !== nothing ||
        _fail(r.label, "this response family takes no $slot predictor")
    any(p -> p.name === s.predictor, plan.predictors) || _fail(r.label,
        "$slot addresses unknown predictor $(s.predictor)")
    return nothing
end

# Bound scale data must satisfy their distribution's domain and row count.
# Arguments that read a sampled value are checked by the value graph and
# density endpoint because their values depend on the query.
function _validate_scale_data(r::LikelihoodSpec, plan::StructuralPlan)
    if r.family === MixtureFam
        for s in r.mixture_scales
            _validate_scale_data_use(r, plan, s)
        end
        return nothing
    end
    return _validate_scale_data_use(r, plan, r.scale)
end

function _validate_scale_data_use(r::LikelihoodSpec, plan::StructuralPlan, s)
    (s === nothing || s isa Real) && return nothing
    # A predictor-fed scale is an n_obs LP by construction (design over the
    # bound rows); there is no column length to check at bind, only the values
    # of one that reads no coefficient.
    if s isa ScalePredictorRef
        col = _fixed_predictor_value(r, plan, s)
        col === nothing || _check_scale_domain(r, col, s.predictor)
        return nothing
    end
    s isa Symbol || return nothing
    # A data-only scalar definition used as a scale is materialized at bind.
    # Validate that value just like a caller-supplied scale; live definitions
    # and sampled parameters have no bound value here.
    (s in _union_name_set(plan) || s in _all_name_set(plan)) &&
        !haskey(plan.columns, s) && return nothing
    haskey(plan.columns, s) ||
        _fail(r.label, "scale references unknown name $s")
    value = plan.columns[s]
    _supplied(value) || return nothing
    col = value isa Number ? value : _response_slot_column(plan, r, s, "scale column")
    _check_scale_domain(r, col, _slot_value_label(plan, s))
    # The observation domain validates every broadcast dimension.
    return nothing
end

function _check_scale_domain(r::LikelihoodSpec, col, s)
    if r.family === HurdlePoissonFam
        (eltype(col) <: Real && all(isfinite, col) &&
            all(x -> 0 <= x <= 1, col)) ||
            _fail(r.label, "per-observation p_zero $s must be finite " *
                "numerics in [0, 1]")
    elseif r.family === NegativeBinomialFam
        (eltype(col) <: Real && all(isfinite, col) &&
            all(x -> 0 <= x <= 1, col)) ||
            _fail(r.label, "per-observation NB1 p $s must be finite " *
                "numerics in [0, 1]")
    else
        (eltype(col) <: Real && all(isfinite, col) && all(>(0), col)) ||
            _fail(r.label, "per-observation scale $s must be finite positive numerics")
    end
    return nothing
end

# A generated name means nothing to the author of a computed argument: a
# refusal says what they wrote.
function _slot_value_label(plan::StructuralPlan, name::Symbol)
    _generated_value_name(name) || return String(name)
    ex = get(first(_definition_exprs(plan)), name, nothing)
    ex === nothing && return String(name)
    if _is_plate_column_expr(ex)
        column = _selected_column_read(ex)
        return column === nothing ? "computed in a plate cell" : String(column)
    end
    return "`$(_authored_spelling(ex))`"
end

# Lowering's own names: `_rkppl_…`, and the generated `##_rkppl_selected#…`
# columns of a cell's arguments (`ReactiveKernels._kernel_gensym`).
_generated_value_name(name::Symbol) = startswith(String(name), "_rkppl_") ||
    Base.isgensym(name) && occursin("_rkppl_", String(name))

# The data column a selected argument column reads at each authored index, or
# `nothing`: `z[i]` in `y[i] ~ ZeroInflatedPoisson(rate, z[i])`, which the cell
# checks as one number (`_one_distribution_argument`). Its plate cell reads
# `_ppl_linear_z = Base.vec(z)` at the cell's position (`_plate_column_expr`).
function _selected_column_read(ex)
    _selected_plate_indices(ex) === nothing && return nothing
    lam = ex.args[2]
    params = Meta.isexpr(lam.args[1], :tuple) ? lam.args[1].args : Any[lam.args[1]]
    body = Any[a for a in lam.args[2].args if !(a isa LineNumberNode)]
    length(body) == 2 || return nothing
    shared, value = body
    checked = _checked_distribution_argument(value)
    checked === nothing || (value = checked)
    Meta.isexpr(shared, :(=), 2) && Meta.isexpr(shared.args[2], :call, 2) &&
        shared.args[2].args[1] == GlobalRef(Base, :vec) || return nothing
    column = shared.args[2].args[2]
    column isa Symbol && Meta.isexpr(value, :ref, 2) &&
        value.args[1] === shared.args[1] && value.args[2] === first(params) ||
        return nothing
    return column
end

# A cell argument's private column (`n2[i]` in `k2[i] ~ Binomial(n2[i], p)`,
# `_selected_column_read`) reads its data column at each index of the cell's
# authored range, so a `BoundsError` there is that column not covering the
# range: the refusal names the column, as the response's own operand check
# does, not the generated name of the column that read it.
function _selected_column_bounds(exprs, nm::Symbol, e)
    e isa BoundsError && _generated_value_name(nm) || return nothing
    ex = get(exprs, nm, nothing)
    ex !== nothing && _is_plate_column_expr(ex) || return nothing
    column = _selected_column_read(ex)
    column === nothing && return nothing
    _fail(:bind, "indexed operand $column does not cover the authored response range")
end

# The value of a predictor-fed slot whose definition reads no coefficient
# (`zz = z .- 0.1`, offsets only), over the rows its response observes, or
# `nothing` for a predictor whose value depends on the query or on an input
# this binding leaves absent.
function _fixed_predictor_value(r::LikelihoodSpec, plan::StructuralPlan,
        s::ScalePredictorRef)
    terms = _predictor(plan, s.predictor).terms
    names = _all_name_set(plan)
    all(t -> t.kind === OffsetTerm &&
        _reads_data_only(plan, only(t.columns), names, Set{Symbol}()), terms) ||
        return nothing
    readsabsent = _absent_definition_sources(plan, plan.columns)
    all(t -> _supplied(get(plan.columns, only(t.columns), nothing)) &&
        !haskey(readsabsent, only(t.columns)), terms) || return nothing
    lp = mapreduce((a, b) -> a .+ b, terms) do t
        _bound_data_value(plan, only(t.columns), r.label, "predictor $(s.predictor)")
    end
    value = _eval_value_expr(_inverse_link_expr(s.link, :lp), _ -> lp, r.label)
    return value isa Number ? value :
        _response_slot_column(plan, r, s.predictor, "predictor"; value)
end

# Student degrees of freedom: required (a sampled parameter/assignment
# name, a finite-positive literal, or a predictor-fed per-observation nu),
# scalar or per observation. Declared value nodes resolve structurally;
# binding checks a fixed value (`_validate_auxiliary_data`) and the density
# endpoint guards a live one.
function _validate_nu(r::LikelihoodSpec, plan::StructuralPlan)
    if r.family !== StudentTFam
        r.nu === nothing ||
            _fail(r.label, "only Student responses take nu (degrees of freedom)")
        return nothing
    end
    n = r.nu
    n === nothing &&
        _fail(r.label, "Student response requires nu (degrees of freedom, " *
            "parameter, literal, or predictor)")
    if n isa ScalePredictorRef
        return _validate_scale_predictor_use(r, plan, n, r.family,
            [r.predictor], "nu")
    end
    n isa Real && ((isfinite(n) && n > 0) ||
        _fail(r.label, "nu literal must be finite positive"))
    n isa Symbol && (n in _all_name_set(plan) || haskey(plan.columns, n) ||
        !isbound(plan) || _fail(r.label, "nu references unknown name $n"))
    return nothing
end

# Zero-inflation probability: required (a sampled parameter/assignment
# name, a literal in [0, 1], or a predictor-fed zi submodel), scalar or
# per-observation value. Declared value nodes resolve structurally;
# binding checks a fixed value (`_validate_auxiliary_data`) and the density
# endpoint guards a live one.
function _validate_zi(r::LikelihoodSpec, plan::StructuralPlan)
    if r.family !== ZeroInflatedPoissonFam &&
            r.family !== ZeroInflatedBinomialFam
        r.zi === nothing ||
            _fail(r.label, "only ZIP/ZIB responses take zi (zero-inflation probability)")
        return nothing
    end
    z = r.zi
    z === nothing &&
        _fail(r.label, "ZIP/ZIB response requires zi (zero-inflation " *
            "probability, parameter or literal)")
    z isa ScalePredictorRef && return _validate_zi_predictor(r, plan, z)
    z isa Real && ((isfinite(z) && 0 <= z <= 1) ||
        _fail(r.label, "zi literal must lie in [0, 1]"))
    z isa Symbol && (z in _all_name_set(plan) || haskey(plan.columns, z) ||
        !isbound(plan) || _fail(r.label, "zi references unknown name $z"))
    return nothing
end

# Data arguments resolve at binding, like scales: a column, a data-only
# definition (which binding materialized) and a predictor that reads no
# coefficient. Live definitions and sampled values keep the ordinary
# endpoint's lazy support guard.
function _validate_auxiliary_data(r::LikelihoodSpec, plan::StructuralPlan, value,
        slot::Symbol)
    if value isa ScalePredictorRef
        selected = _fixed_predictor_value(r, plan, value)
        selected === nothing ||
            _check_auxiliary_domain(r, selected, value.predictor, slot)
        return nothing
    end
    value isa Symbol || return nothing
    value in _all_name_set(plan) && !haskey(plan.columns, value) && return nothing
    haskey(plan.columns, value) ||
        _fail(r.label, "$slot references unknown name $value")
    data = plan.columns[value]
    _supplied(data) || return nothing
    selected = data isa Number ? data :
        _response_slot_column(plan, r, value, "$slot data")
    return _check_auxiliary_domain(r, selected, _slot_value_label(plan, value), slot)
end

function _check_auxiliary_domain(r::LikelihoodSpec, selected, value, slot::Symbol)
    (eltype(selected) <: Real && all(isfinite, selected)) ||
        _fail(r.label, "$slot data $value must be finite real numerics")
    if slot === :nu
        all(>(0), selected) ||
            _fail(r.label, "nu data $value must be finite positive numerics")
    else
        all(x -> 0 <= x <= 1, selected) ||
            _fail(r.label, "zi data $value must lie in [0, 1]")
    end
    return nothing
end

# The zero-inflation slot uses the same per-use link semantics as scale.
function _validate_zi_predictor(r::LikelihoodSpec, plan::StructuralPlan,
        z::ScalePredictorRef)
    any(p -> p.name === z.predictor, plan.predictors) || _fail(r.label,
        "zi addresses unknown predictor $(z.predictor)")
    return nothing
end

# VonMises principal interval: `nothing` for exact `VonMises` (moving
# support), or the `(lo, hi)` literal pair for `CircularVonMises`
# (half-open support) — the BRM `_brm_circular_interval` rule:
# finite endpoints, `lo < hi`, width exactly `2pi` (within `8eps`,
# the shared tolerance). Only VonMises responses take it.
function _validate_interval(r::LikelihoodSpec, plan::StructuralPlan)
    if r.family !== VonMisesFam
        r.interval === nothing ||
            _fail(r.label, "only VonMises responses take interval " *
                "(principal-interval endpoints)")
        return nothing
    end
    r.interval === nothing && return nothing
    for a in r.interval
        a isa Real || a in _all_name_set(plan) ||
            (!isbound(plan) || haskey(plan.columns, a)) || _fail(r.label,
                "interval references unknown name $a")
    end
    # Live endpoints are checked in the generated cell, before modulo or
    # density evaluation. Literal endpoints can be checked immediately.
    if all(a -> a isa Real, r.interval)
        lo, hi = r.interval
        (isfinite(lo) && isfinite(hi) && lo < hi) || _fail(r.label,
            "VonMises interval must be finite with lo < hi")
        isapprox(hi - lo, 2 * Float64(pi); rtol = 8eps(Float64),
            atol = 8eps(Float64)) || _fail(r.label,
                "VonMises interval must have length 2pi")
    end
    return nothing
end

function _validate_trials(r::LikelihoodSpec, plan::StructuralPlan)
    if r.family === MultinomialFam
        return _validate_multinomial_trials(r, plan)
    end
    if r.family === MixtureFam
        return _validate_mixture_trials(r, plan)
    end
    if !_is_binomial_family(r.family)
        r.trials === nothing ||
            _fail(r.label, "only Binomial/BetaBinomial2/Multinomial responses take trials")
        return nothing
    end
    what = r.family === BetaBinomial2Fam ? "BetaBinomial2 response" :
        r.family === ZeroInflatedBinomialFam ? "ZeroInflatedBinomial response" :
        "Binomial response"
    r.trials === nothing && _fail(r.label,
        "$what requires trials (Int column or literal)")
    return _validate_trials_values(r, plan, what)
end

# Binomial-component mixtures share one trials use (SB's
# identical-expression rule holds structurally — one field); every
# other component family takes none.
function _validate_mixture_trials(r::LikelihoodSpec, plan::StructuralPlan)
    if r.mixture_family === BinomialLogitFam
        (r.trials !== nothing || !isempty(r.mixture_trials)) ||
            _fail(r.label, "mixture over Binomial requires trials")
        if isempty(r.mixture_trials)
            return _validate_trials_values(r, plan, "mixture response")
        end
        for t in r.mixture_trials
            # An observation can be outside one component's support; that
            # component contributes zero probability to the mixture.
            _validate_trials_values(_with(r; trials = t), plan,
                "mixture component"; check_support = false)
        end
        return nothing
    end
    r.trials === nothing ||
        _fail(r.label, "only Binomial mixtures take trials")
    return nothing
end

function _validate_trials_values(r::LikelihoodSpec, plan::StructuralPlan,
        what::AbstractString; check_support::Bool = true)
    ycol = _response_slot_column(plan, r, r.response, "response")
    # Absent counts have no support to check; the trials still validate.
    check_support &= _supplied(ycol)
    t = r.trials
    t isa TrialsValue && return _validate_state_trials(r, plan, t, what)
    if t isa Int
        t >= 0 || _fail(r.label, "trials literal must be non-negative")
        (!check_support || r.evidence.kind in (:censored, :interval_censored) ||
            all(ycol .<= t)) ||
            _fail(r.label, "$what exceeds trials $t")
        return nothing
    end
    # Bound data or a data-only definition, which binds as data
    # (`_module_data_names`). A number broadcasts over every row.
    haskey(plan.columns, t) ||
        _fail(r.label, "trials $t missing")
    col = plan.columns[t] isa Number ? plan.columns[t] :
        _response_slot_column(plan, r, t, "trials column")
    (eltype(col) <: Integer && eltype(col) !== Bool) ||
        _fail(r.label, "trials $t must hold integers")
    all(>=(0), col) ||
        _fail(r.label, "trials $t must be non-negative")
    # The observation domain validates every broadcast dimension.
    if r.mi_jobs !== nothing && !(col isa Number)
        n = _response_rows(plan, r)
        length(col) == n ||
            _fail(r.label, "trials column length $(length(col)) ≠ n_obs $n")
    end
    observed_trials = r.mi_jobs === nothing || col isa Number ? col :
        col[plan.columns[r.mi_jobs]]
    (!check_support || r.evidence.kind in (:censored, :interval_censored) ||
        all(ycol .<= observed_trials)) ||
        _fail(r.label, "$what exceeds trials in some row")
    return nothing
end

# Trials read from the model: an integer parameter (a scalar, an array with
# one entry per observation, a plate's per-index integers) or a definition.
# Their values come with each evaluation's integer state, so the observed
# counts' support against them is the density's own guard (`-Inf` above the
# trials), not a binding check.
function _validate_state_trials(r::LikelihoodSpec, plan::StructuralPlan,
        t::TrialsValue, what::AbstractString)
    for group in (plan.parameters, plan.array_parameters, plan.plate_parameters),
            p in group
        p.name === t.name || continue
        _integer_parameter(p) && return nothing
        _fail(r.label, "$what trials $(t.name) must hold integers: " *
            "`$(t.name)` is a continuous parameter")
    end
    any(v -> v.name === t.name, plan.vector_parameters) &&
        _fail(r.label, "$what trials $(t.name) must hold integers: " *
            "`$(t.name)` is a vector parameter")
    names = _all_name_set(plan)
    t.name in names ||
        _fail(r.label, "$what trials $(t.name) is not a model value")
    # A definition holds integers only when it reads integer state and data,
    # as a gather index does; a value computed from a real-valued parameter
    # is no trial count.
    _reads_integer_index(plan, t.name, names, Set{Symbol}()) ||
        _fail(r.label, "$what trials $(t.name) must hold integers: it reads " *
            "a real-valued parameter")
    return nothing
end

# Multinomial trials: an Int literal or raw Int column, and every row's
# count sum meets N exactly (Stan's multinomial errors otherwise — fail
# closed here instead of flowing a wrong value).
function _validate_multinomial_trials(r::LikelihoodSpec, plan::StructuralPlan)
    t = r.trials
    t === nothing && _fail(r.label,
        "Multinomial response requires trials (Int column or literal)")
    counts = [r.response; r.count_columns...]
    # Absent counts have no row sums to check; the trials still validate.
    supplied = all(c -> _supplied(plan.columns[c]), counts)
    n = r.mi_jobs === nothing ? _response_rows(plan, r) : length(plan.columns[r.mi_jobs])
    rowsums = zeros(Int, n)
    supplied && for c in counts
        rowsums .+= plan.columns[c]
    end
    if t isa Int
        t >= 0 || _fail(r.label, "Multinomial trials literal must be non-negative")
        !supplied || all(rowsums .== t) ||
            _fail(r.label, "multinomial row counts must sum to trials $t " *
                "in every row")
        return nothing
    end
    haskey(plan.columns, t) ||
        _fail(r.label, "trials $t missing")
    col = plan.columns[t] isa Number ? plan.columns[t] :
        _vector_column(plan.columns, t, r.label, "trials column")
    (eltype(col) <: Integer && eltype(col) !== Bool) ||
        _fail(r.label, "trials $t must hold integers")
    all(>=(0), col) ||
        _fail(r.label, "trials $t must be non-negative")
    observed_trials = r.mi_jobs === nothing || col isa Number ? col :
        col[plan.columns[r.mi_jobs]]
    !supplied || all(rowsums .== observed_trials) ||
        _fail(r.label, "multinomial row counts must sum to trials in every row")
    return nothing
end

# Ordinal extras at data level: a discrimination column is raw finite
# positive numerics of length n_obs (a literal validated structurally; a
# predictor names a modeled scale whose support is checked at execution),
# and threshold design columns are raw finite numerics of length n_obs.
function _validate_ordinal_data(r::LikelihoodSpec, plan::StructuralPlan)
    r.family === OrdinalFam || return nothing
    d = r.discrimination
    if d isa Symbol && any(p -> p.name === d, plan.predictors) &&
            haskey(plan.columns, d)
        _fail(r.label, "discrimination $d is both a predictor and a data " *
            "column — ambiguous (rename one)")
    end
    if d isa Symbol && !any(p -> p.name === d, plan.predictors)
        _is_derived(plan, d) && _fail(r.label,
            "discrimination column $d is derived — slice-2 binds " *
            "discrimination raw (derived columns need shape metadata — planned)")
        haskey(plan.columns, d) || _fail(r.label,
            "discrimination $d must be a data column or a " *
            "predictor (a modeled scale)")
        col = _vector_column(plan.columns, d, r.label, "discrimination column")
        (eltype(col) <: Real && all(isfinite, col) && all(>(0), col)) ||
            _fail(r.label, "discrimination column $d must be finite " *
                "positive numerics")
    end
    for c in r.threshold_columns
        _is_derived(plan, c) && _fail(r.label,
            "threshold column $c is derived — slice-2 binds threshold " *
            "design raw (derived columns need shape metadata — planned)")
        haskey(plan.columns, c) ||
            _fail(r.label, "threshold column $c missing")
        col = _vector_column(plan.columns, c, r.label, "threshold column")
        (eltype(col) <: Real && all(isfinite, col)) ||
            _fail(r.label, "threshold column $c must be finite numerics")
    end
    # Against computed thresholds the program checks the matrix's width.
    if r.threshold_effects !== nothing && !_computed_thresholds(plan, r) &&
            haskey(plan.columns, r.threshold_effects)
        _ordinal_effects_matrix(plan.columns[r.threshold_effects],
            _response_rows(plan, r), r.n_levels)
    end
    return nothing
end

function _validate_weights(r::LikelihoodSpec, plan::StructuralPlan)
    r.weights === nothing && return nothing
    haskey(plan.columns, r.weights) ||
        _fail(r.label, "weights column $(r.weights) missing")
    col = _response_slot_column(plan, r, r.weights, "weights column")
    eltype(col) <: Real && all(isfinite, col) && all(>=(0), col) ||
        _fail(r.label, "frequency weights must be finite non-negative numerics")
    return nothing
end

function _validate_evidence_structure(r::LikelihoodSpec, plan::StructuralPlan)
    ev = r.evidence
    ev.kind in (:none, :truncated, :censored, :interval_censored) ||
        _fail(r.label, "evidence kind $(ev.kind) unknown")
    ev.kind === :none && return nothing
    r.family in (MvNormalCholeskyFam, MultinomialFam) &&
        _fail(r.label, "scalar evidence bounds require a univariate distribution")
    for b in (ev.lower, ev.upper)
        isbound(plan) && b isa Symbol && b ∉ _all_name_set(plan) && !haskey(plan.columns, b) &&
            _fail(r.label, "evidence bound $b is not a declared value")
    end
    if ev.kind === :interval_censored
        ev.lower === nothing ||
            _fail(r.label, "interval evidence takes no lower (the response is the lower endpoint)")
        ev.upper === nothing &&
            _fail(r.label, "interval evidence requires an upper bound")
    end
    return nothing
end

function _validate_evidence_data(r::LikelihoodSpec, plan::StructuralPlan)
    ev = r.evidence
    ev.kind === :none && return nothing
    lo = _bound_values(ev.lower, :lower, r, plan)
    hi = _bound_values(ev.upper, :upper, r, plan)
    if r.mi_jobs !== nothing
        jobs = plan.columns[r.mi_jobs]
        lo = lo isa AbstractArray ? lo[jobs] : lo
        hi = hi isa AbstractArray ? hi[jobs] : hi
    end
    if ev.kind === :interval_censored
        resp = _response_slot_column(plan, r, r.response, "response")
        # An absent response has no endpoints to check; the bound still validates.
        _supplied(resp) || return nothing
        all(isfinite, resp) ||
            _fail(r.label, "interval evidence requires finite response values")
        (hi === nothing || all(resp .< hi)) ||
            _fail(r.label, "interval evidence requires response < upper every row")
        return nothing
    end
    (lo === nothing || hi === nothing || all(lo .<= hi)) ||
        _fail(r.label, "evidence requires lower ≤ upper every row")
    resp = _response_slot_column(plan, r, r.response, "response")
    # An absent response has no values to check against its bounds, which
    # still validate.
    _supplied(resp) || return nothing
    below = lo === nothing ? false : resp .< lo
    above = hi === nothing ? false : resp .> hi
    bad = lo === nothing && hi === nothing ? Int[] : findall(below .| above)
    if r.mi_jobs !== nothing && r.range !== nothing
        # A loop, not `findall` on the untyped column: that call dispatches to
        # SparseArrays' matrix method, which a package adding `lastindex`
        # invalidates (snag downstream-workl-75f8cba4).
        jobs = plan.columns[r.mi_jobs]
        selected = Int[]
        for i in eachindex(jobs)
            jobs[i] in r.range && push!(selected, i)
        end
        filter!(i -> i in selected, bad)
    end
    isempty(bad) || _fail(r.label,
        "response $(r.response) is outside its $(ev.kind) bounds " *
        "at rows $(join(bad, ", ")) (requires lower ≤ response ≤ upper)")
    return nothing
end

function _bound_values(bound, side, r::LikelihoodSpec, plan::StructuralPlan)
    bound === nothing && return nothing
    value = bound isa Real ? bound : get(plan.columns, bound, nothing)
    # Live bounds are validated by the generated cell; bound data retain
    # their Julia broadcast axes and are gathered once for packed outcomes.
    value === nothing && return nothing
    # Parsing turns a literal infinity into a missing side (`nothing`).
    bound isa Real && !isfinite(bound) && _fail(r.label, "$side bound must be finite")
    # Bound data may hold its side's infinity (`-Inf` below, `Inf` above):
    # it removes that bound, for every row or for the rows holding it, as
    # the literal spelling does. NaN and the opposite infinity bound nothing.
    open = side === :lower ? -Inf : Inf
    valid(x) = isfinite(x) || x == open
    if value isa Real
        valid(value) || _fail(r.label, "$side bound must be finite or $open (no $side bound)")
        return Float64(value)
    end
    value = _response_slot_column(plan, r, bound, "$side bound")
    eltype(value) <: Real && all(valid, value) ||
        _fail(r.label, "$side bound must contain finite numerics or $open (no $side bound)")
    return value
end

const _ROLE_RANK = Dict{Symbol,Int}(
    :data => 1, :predictor => 2, :group => 3, :weight => 4, :evidence => 5,
    :trials => 6, :response => 7,
)

_upgrade_role!(roles, col, role) =
    _ROLE_RANK[roles[col]] < _ROLE_RANK[role] && (roles[col] = role)

function _bind_nrows(columns::AbstractDict{Symbol}, managed::Tuple)
    for (k, v) in columns
        any(s -> k in s, managed) && continue
        # A number or a higher-dimensional array has no observation axis.
        (v isa Number || ndims(v) > 2) && continue
        return _column_nrows(v)
    end
    throw(ContractValidationError(
        "[bind] cannot derive n_obs: every crossed column is mi-managed " *
        "(an mi-only column set carries no length-n anchor)"))
end

# Bind-time materialization of derived responses: a response over a
# derived column (`ly = log.(earn)` then `ly .~ ...`) evaluates its
# (structure-proven) expression over the bound columns and joins them,
# so every downstream consumer — roles, n_obs, validation, generation —
# reads it exactly like a raw column. The in-graph local (`ly =
# log.(earn)` in `_assignment_statements`) recomputes the identical value
# (same expression, same inputs); `bound=` folds the data-only duplicate
# on compiled paths.
# ── Functions as values: bind-time data definitions ───────────────────
# A definition whose expression calls a module function and reads only
# data (raw columns or other data-only definitions) is data: `bind_data`
# evaluates bind-time definitions once, as plain Julia, and binds each value
# under the definition's name. Every consumer reads it exactly like a bound
# column — the generated kernel takes it as a data argument (bound by
# `prepare_query`), never recomputing it. A derived column (observation
# aligned) must come out a length-n_obs vector and validates as a column;
# a model-level assignment may be any number, vector or matrix. Whole-value
# definitions used only by parameter-dependent calls fold at preparation.

function _same_data_definition_split(a, b)
    a === b && return true
    (a === nothing || b === nothing) && return false
    spelling(d) = (d.name, d.expr, d.label)
    return all(k -> map(spelling, a[k]) == map(spelling, b[k]), keys(a))
end

# Expose the same eager data-only subexpressions that generation would split
# for preparation. Named definitions let binding stage the subset needed for
# metadata too: a helper inside `g(data) .+ exp.(z)` must have its real shape
# before a downstream visible kernel's output axes are queried. This walk
# reads names only, and the splitter never enters lazy arms or plate cells.
function _split_data_definitions(plan::StructuralPlan, raw::Set{Symbol})
    split = _structural(plan, (:split_data_definitions, _names_id(plan, raw));
            columns = :none, fresh = false, same = _same_data_definition_split) do
        definitions = Dict{Symbol,Any}(d.name => d for d in _definitions(plan))
        dataonly = copy(raw)
        taken = union(raw, _all_names(plan))
        rewritten = Dict{Symbol,Any}()
        added = AssignmentSpec[]
        # Rebinding can pass a bound plan. Dependency order needs no values;
        # its bound validation must not run inside this structural cache.
        unbound = _with(plan; columns = Dict{Symbol,ColumnData}(), n_obs = 0)
        for name in topological_order(unbound)
            haskey(definitions, name) || continue
            d = definitions[name]
            if _definition_reads(d.expr) ⊆ dataonly
                push!(dataonly, name)
                continue
            end
            stmts = Expr[]
            ex = _split_data_calls!(stmts, name, d.expr, dataonly;
                taken, prefix = :_rkppl_data_)
            isempty(stmts) && continue
            rewritten[name] = ex
            for stmt in stmts
                tmp, rhs = stmt.args
                push!(added, AssignmentSpec(tmp, rhs, d.label))
                push!(dataonly, tmp)
            end
        end
        isempty(added) && return nothing
        rewrite(d) = haskey(rewritten, d.name) ?
            _with(d; expr = rewritten[d.name]) : d
        (; assignments = [map(rewrite, plan.assignments); added],
            derived = map(rewrite, plan.derived))
    end
    return split === nothing ? plan : _with(plan; split...)
end

# Plan names an expression reads (call heads, keyword names and function
# values are not reads).
# The names a definition reads. A plate column reads its inputs and the
# values its cell captures, not its cell's own arguments and locals.
_definition_reads(ex) = _is_plate_column_expr(ex) ? _plate_column_reads(ex) :
    _expr_value_symbols(ex)
function _plate_column_reads(ex)
    call, lam = ex.args
    reads = Set{Symbol}()
    foreach(a -> _expr_value_symbols(a, reads), (call::Expr).args[2:end])
    formals = Meta.isexpr(lam.args[1], :tuple) ? lam.args[1].args : Any[lam.args[1]]
    cell = Set{Symbol}(f for f in formals if f isa Symbol)
    body = Meta.isexpr(lam.args[2], :block) ? lam.args[2].args : Any[lam.args[2]]
    for st in body
        st isa LineNumberNode && continue
        if Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol
            union!(reads, setdiff(_cell_statement_reads(st.args[2]), cell))
            push!(cell, st.args[1])
        else
            union!(reads, setdiff(_cell_statement_reads(st), cell))
        end
    end
    return reads
end

# The names a cell statement reads. A block a call takes in it (a `@scan`'s
# step, `scan(…) do a_prev, k …`) binds its own formals and names: through it
# the cell reads its call's arguments and its body's free names, as a plate
# column's cell does.
function _cell_statement_reads(st)
    blocks = Expr[]
    reads = _expr_value_symbols(_strip_do_blocks!(blocks, st))
    foreach(b -> union!(reads, _plate_column_reads(b)), blocks)
    reads
end
_strip_do_blocks!(blocks, ex) = ex
function _strip_do_blocks!(blocks, ex::Expr)
    if Meta.isexpr(ex, :do, 2) && Meta.isexpr(ex.args[1], :call) &&
            Meta.isexpr(ex.args[2], :->) && !_is_plate_column_expr(ex)
        push!(blocks, ex)
        return nothing
    end
    Expr(ex.head, Any[_strip_do_blocks!(blocks, a) for a in ex.args]...)
end

# One lane value of a plate input at cell `k`: a `Ref` is shared by every cell.
_plate_lane_value(lane::Base.RefValue, k) = lane[]
_plate_lane_value(lane, k) = lane[k]

# Missing-observation guards wrap a whole cell body. Interpret that branch
# lazily, sharing the cell's locals with its selected block; its other arm
# may contain an invalid data index and must not be evaluated.
function _eval_plate_cell(ex, cell, read, label)
    if Meta.isexpr(ex, :block)
        value = nothing
        for st in ex.args
            st isa LineNumberNode && continue
            value = _eval_plate_cell(st, cell, read, label)
        end
        return value
    elseif Meta.isexpr(ex, :if)
        arm = _eval_value_expr(ex.args[1], read, label) ? 2 : 3
        return arm <= length(ex.args) ?
            _eval_plate_cell(ex.args[arm], cell, read, label) : nothing
    elseif Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol
        return cell[ex.args[1]] = _eval_value_expr(ex.args[2], read, label)
    end
    return _eval_value_expr(ex, read, label)
end

# A block a call takes (a nested plate's cell, a `@scan`'s step): the
# interpreter below evaluates no `do` block.
_contains_do_block(ex) = ex isa Expr && (ex.head === :do || any(_contains_do_block, ex.args))

_contains_endpoint_call(ex) = ex isa Expr &&
    (_constructed_endpoint_call(ex) || any(_contains_endpoint_call, ex.args))

# A retained column as its native kernel, used for both binding data-only
# plates and inferring the result type of a sampled location.
function _plate_column_kernel(ex, names)
    result = _cell_scan_fresh!(Set(names), :_ppl_bound_cells)
    signature = Expr(:call, :_ppl_bound_plate, names...)
    body = Expr(:block, Expr(:(=), result, ex), Expr(:return, result))
    return _eval_kernel_def(Expr(:(=), signature, body))
end

# A data-only plate column at binding: the cell, once per index, over the
# zipped inputs (`plate(lanes...) do args...; cell; end`).
function _eval_plate_column(ex, lookup, label)
    # A nested plate can have no subjects at one endpoint, or no endpoints.
    # Evaluate its authored graph with typed data inputs. The interpreter
    # below cannot infer the element type of an empty cell from its AST.
    # A cell that calls a constructed law's endpoint (`normal(0.0, 1.0).logpdf(x)`,
    # an observed scan's entry density whose law has only written numbers)
    # is a kernel graph value, which the interpreter does not evaluate either,
    # and so is a cell holding a data-only `@scan` (`a[t] = 0.5a[t - 1] + x[t, j]`).
    if _contains_do_block(ex.args[2]) || _contains_endpoint_call(ex.args[2])
        names = sort!(collect(_plate_column_reads(ex)))
        spec = _plate_column_kernel(ex, names)
        return Base.invokelatest(spec, map(lookup, names)...)
    end
    call, lam = ex.args
    lanes = Any[_eval_value_expr(a, lookup, label) for a in call.args[2:end]]
    zipped = filter(l -> !(l isa Base.RefValue), lanes)
    isempty(zipped) && throw(ContractValidationError(
        "[bind] $label: a plate column needs a per-index input"))
    n = length(first(zipped))
    all(l -> length(l) == n, zipped) || throw(ContractValidationError(
        "[bind] $label: plate inputs differ in length"))
    if n == 0
        # No iteration can reveal the result type to the interpreter. Use
        # the same typed empty-domain evaluation as a nested plate, without
        # evaluating an otherwise inactive cell just to obtain an exemplar.
        names = sort!(collect(_plate_column_reads(ex)))
        spec = _plate_column_kernel(ex, names)
        return Base.invokelatest(spec, map(lookup, names)...)
    end
    formals = Meta.isexpr(lam.args[1], :tuple) ? lam.args[1].args : Any[lam.args[1]]
    return [begin
        # A loop, not `Dict(… for (f, lane) in zip(formals, lanes))`: the
        # comprehension's closure holds `formals` and `lanes` untyped, and
        # `Dict` of a generator over them asks `IteratorSize`, which a
        # package defining it for its own iterator invalidates (snag
        # downstream-workl-75f8cba4).
        cell = Dict{Symbol,Any}()
        for (f, lane) in zip(formals, lanes)
            cell[f] = _plate_lane_value(lane, k)
        end
        read(nm) = haskey(cell, nm) ? cell[nm] : lookup(nm)
        _eval_plate_cell(lam.args[2], cell, read, label)
    end for k in 1:n]
end

_constructed_endpoint_head(ex) =
    ex isa Expr && ex.head === :. && length(ex.args) == 2 &&
    Meta.isexpr(ex.args[1], :call) && ex.args[2] isa QuoteNode &&
    ex.args[2].value isa Symbol

_constructed_endpoint_call(ex) =
    Meta.isexpr(ex, :call) && !isempty(ex.args) &&
    _constructed_endpoint_head(ex.args[1])

# The names a generator (`f(s) for s in r if c`) reads: its ranges, and its
# body and filters minus the iteration names it binds. `walk(set, ex)` adds
# the names of `ex` to `set`.
function _generator_symbols!(walk, out::Set{Symbol}, ex::Expr)
    inner = Set{Symbol}()
    for it in ex.args[2:end]
        Meta.isexpr(it, :filter) && !isempty(it.args) && walk(inner, it.args[1])
        for i in _generator_clauses(it)
            walk(out, Meta.isexpr(i, :(=)) && length(i.args) == 2 ? i.args[2] : i)
        end
    end
    walk(inner, ex.args[1])
    union!(out, setdiff(inner, _generator_binders(ex)))
    return out
end

# The names an expression that opens a scope reads from outside it, as Julia
# scopes them and lowering leaves them unresolved (`_BINDING_VALUE_HEADS`): a
# function (`(i,) -> w[i]`, a `do` block's, an anonymous `function`) reads its
# body less its parameters and the locals its body assigns (`_lambda_locals`);
# a `let` reads each binding's value outside the names bound after it, and its
# body less every name it binds; a generator reads its ranges, and its body and
# filters less its iteration names. `walk(set, ex)` adds the names of `ex` to
# `set` and returns `set`.
_is_scope_expr(ex) = Meta.isexpr(ex, (:->, :function, :let), 2) ||
    Meta.isexpr(ex, :generator)
function _scope_reads!(walk, out::Set{Symbol}, ex::Expr)
    ex.head === :generator && return _generator_symbols!(walk, out, ex)
    if ex.head === :let
        locals = Set{Symbol}()
        head = ex.args[1]
        for b in (Meta.isexpr(head, :block) ? head.args : Any[head])
            b isa LineNumberNode && continue
            if Meta.isexpr(b, :(=), 2)
                union!(out, setdiff!(walk(Set{Symbol}(), b.args[2]), locals))
                b = b.args[1]
            end
            Meta.isexpr(b, :(::)) && (b = b.args[1])
            _binder_symbols!(locals, b)
        end
        _lambda_assigned!(locals, ex.args[2])
    else
        locals = _lambda_locals(ex)
    end
    return union!(out, setdiff!(walk(Set{Symbol}(), ex.args[2]), locals))
end

# The iteration clauses of one generator argument (`s = r`, or those a
# `:filter` wraps), and the iteration names a generator binds.
_generator_clauses(it) = Meta.isexpr(it, :filter) && !isempty(it.args) ?
    it.args[2:end] : Any[it]
function _generator_binders(ex::Expr)
    binders = Set{Symbol}()
    for it in ex.args[2:end], i in _generator_clauses(it)
        Meta.isexpr(i, :(=)) && length(i.args) == 2 &&
            _binder_symbols!(binders, i.args[1])
    end
    return binders
end

_binder_symbols!(out::Set{Symbol}, b::Symbol) = push!(out, b)
_binder_symbols!(out::Set{Symbol}, b::Expr) =
    (foreach(a -> _binder_symbols!(out, a), b.args); out)
_binder_symbols!(out::Set{Symbol}, b) = out

function _expr_value_symbols(ex, out::Set{Symbol} = Set{Symbol}())
    _is_plate_column_expr(ex) && return union!(out, _plate_column_reads(ex))
    if ex isa Symbol
        push!(out, ex)
    elseif ex isa Expr
        if ex.head === :ref && !isempty(ex.args)
            # `end` and `begin` in an index are positions of the value this
            # reference indexes (`g[2:end]`), not names it reads; a nested
            # reference drops its own. Outside every reference (`2:end`
            # split from `P[2:end, :]`) they stay reads of no bound name, so
            # such a piece is never a data-only value of its own. A `:` index
            # is a whole axis, not a name (`tau[sg, :]`).
            _expr_value_symbols(ex.args[1], out)
            for i in ex.args[2:end]
                i === :(:) && continue
                union!(out, filter!(!_is_endpoint, _expr_value_symbols(i)))
            end
        elseif _is_scope_expr(ex)
            _scope_reads!((o, e) -> _expr_value_symbols(e, o), out, ex)
        elseif ex.head === :kw && length(ex.args) == 2
            _expr_value_symbols(ex.args[2], out)
        elseif _is_lazy_value(ex)
            # A branch arm's locals are not names the definition reads.
            inner = Set{Symbol}()
            foreach(a -> _expr_value_symbols(a, inner), ex.args)
            union!(out, setdiff!(inner, _lazy_value_locals!(Set{Symbol}(), ex)))
        elseif ex.head === :call
            if !isempty(ex.args) && _constructed_endpoint_head(ex.args[1])
                for a in ex.args[1].args[1].args[2:end]
                    _expr_value_symbols(a, out)
                end
            end
            for a in ex.args[2:end]
                _expr_value_symbols(a, out)
            end
        elseif ex.head === :. && length(ex.args) == 2 &&
                ex.args[2] isa Expr && ex.args[2].head === :tuple
            for a in ex.args[2].args
                _expr_value_symbols(a, out)
            end
        else
            for a in ex.args
                ex.head === :tuple && (a = _tuple_field_value(a))
                _expr_value_symbols(a, out)
            end
        end
    end
    return out
end

"""Names of the data-only definitions of `plan`, given the raw
(caller-supplied) column names: assignments and derived columns that call a
module function or fill a bind-time slot, and read only raw data or other
data-only definitions.
Derived responses keep their own materialization. `bind_only` excludes
definitions used only during preparation, while preserving their names
for caller-supplied column collision checks. Once per structure: it reads
the raw names it is given, roles and conditioned names, never the column
table."""
_module_data_names(plan::StructuralPlan, raw::AbstractSet{Symbol};
        bind_only = false, unbound::Bool=false) =
    _structural_set(plan, (:module_data_names, _names_id(plan, raw), bind_only, unbound);
            columns = :none) do
        _uncached_module_data_names(plan, raw; bind_only, unbound)
    end

function _uncached_module_data_names(plan::StructuralPlan, raw::AbstractSet{Symbol};
        bind_only = false, unbound::Bool=false)
    required = Set{Symbol}(r.weights for r in plan.responses if r.weights !== nothing)
    # Runtime range endpoints are binding metadata as well as graph inputs.
    # Keep data-only definitions such as N = size(X, 1) available to range
    # validation, without replacing their expressions by bound values.
    for r in plan.responses
        r.range isa Expr && union!(required, _expr_value_symbols(r.range.args[2]))
    end
    # An auxiliary slot's fixed value validates at bind, like the data it reads.
    for r in plan.responses, slot in (r.scale, r.nu, r.zi, r.mixture_scales...)
        slot isa Symbol && push!(required, slot)
    end
    # Trials are data: a data-only definition there binds, as weights do.
    for r in plan.responses, t in (r.trials, r.mixture_trials...)
        t isa Symbol && push!(required, t)
    end
    # Data cutpoints determine support and must be available to binding's
    # shape and observation checks, including selected plate definitions.
    for r in plan.responses
        r.thresholds === nothing || _computed_thresholds(plan, r) ||
            push!(required, _threshold_name(r.thresholds))
    end
    for p in plan.array_parameters, d in p.dims
        g = _level_pool_source(d)
        g === nothing || push!(required, g)
        _is_bound_extent_dim(d) && union!(required, _expr_value_symbols(d))
    end
    for p in plan.vector_parameters
        p.extent_expr === nothing || union!(required, _expr_value_symbols(p.extent_expr))
    end
    for p in plan.plate_parameters
        if p.range isa Symbol
            push!(required, p.range)
        elseif _plate_count_range(p.range)
            # Binding evaluates the count, so its definitions bind as data.
            union!(required, _expr_value_symbols(p.range))
        elseif p.range isa Expr
            push!(required, p.range.args[2])
        end
    end
    for s in plan.scans
        s.hi isa Symbol && push!(required, s.hi)
    end
    nodes = Dict{Symbol,Any}()
    for a in plan.assignments
        # Literal definitions can be dependencies of a module call, such
        # as the library's named reference dose. They are data-only too.
        nodes[a.name] = a.expr
    end
    for d in plan.derived
        nodes[d.name] = d.expr
    end
    function indices(ex)
        ex isa Expr || return nothing
        if ex.head === :ref && length(ex.args) >= 2 && ex.args[2] isa Symbol
            push!(required, ex.args[2])
        end
        foreach(indices, ex.args)
        return nothing
    end
    foreach(indices, values(nodes))
    resps = union(Set{Symbol}(r.response for r in plan.responses),
        _derived_response_names(plan))
    known = _all_names(plan)
    memo = Dict{Symbol,Bool}()
    function dataonly(nm, active)
        haskey(memo, nm) && return memo[nm]
        nm in active && return false
        push!(active, nm)
        ok = all(s -> s in raw || (unbound && s ∉ known) ||
                (haskey(nodes, s) && dataonly(s, active)),
            _definition_reads(nodes[nm]))
        delete!(active, nm)
        memo[nm] = ok
        return ok
    end
    axes = Set{Symbol}()
    function gather_indices(ex)
        ex isa Expr || return
        if ex.head === :ref && length(ex.args) >= 2 &&
                ex.args[1] isa Symbol &&
                (_is_array_param(plan, ex.args[1]) ||
                    _is_array_assignment(plan, ex.args[1]))
            for idx in ex.args[2:end]
                idx isa Symbol && push!(axes, idx)
            end
        end
        # An array plate column's level codes gather by the labels of
        # their first column (`_ppl_codes(g, h)`, `_ppl_axis_codes(g, z, j)`).
        if ex.head === :call && length(ex.args) >= 3 &&
                _symbol_in(ex.args[1], (:_ppl_codes, :_ppl_axis_codes)) &&
                ex.args[2] isa Symbol
            push!(axes, ex.args[2])
        end
        foreach(gather_indices, ex.args)
    end
    foreach(gather_indices, values(nodes))
    # Follow metadata through named compositions as well as direct kernel
    # arguments. A sampled expression can still need a data-only operand's
    # descriptor. Kernel plates expose only their metadata inputs, so this
    # traversal does not pull shared cell captures into binding.
    metadata_seen = Set{Symbol}()
    function metadata_input(ex)
        if ex isa Symbol
            ex in metadata_seen && return
            push!(metadata_seen, ex)
            push!(axes, ex)
            haskey(nodes, ex) && metadata_input(nodes[ex])
            return
        end
        ex isa Expr || return
        if _is_plate_column_expr(ex)
            for arg in ex.args[1].args[2:end]
                Meta.isexpr(arg, :call, 2) && arg.args[1] === :Ref && continue
                metadata_input(arg)
            end
        elseif ex.head === :call && !isempty(ex.args)
            f = ReactiveKernels._metadata_callable(ex.args[1], @__MODULE__, keys(nodes))
            args = ex.args[2:end]
            if f isa KernelSpec && length(args) == length(inputs(f)) &&
                    !any(a -> a isa Expr && a.head in (:parameters, :kw, :...), args)
                foreach(i -> metadata_input(args[i]), ReactiveKernels._kernel_metadata_inputs(f))
            else
                foreach(metadata_input, args)
            end
        elseif ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
            foreach(metadata_input, ex.args[2].args)
        elseif Meta.isexpr(ex, :kw, 2)
            metadata_input(ex.args[2])
        elseif ex.head in (:ref, :tuple, :vect, :parameters)
            foreach(metadata_input, ex.args)
        end
    end
    # Visible kernel outputs need descriptors for their array operands as
    # well as their plate domains. Otherwise, a data-only tuple component
    # feeding a concatenation or gather stays deferred until preparation,
    # too late for output-axis analysis. Shared plate captures stay deferred.
    function kernel_metadata_inputs(ex)
        ex isa Expr || return
        if ex.head === :call && !isempty(ex.args)
            f = ReactiveKernels._metadata_callable(ex.args[1], @__MODULE__, keys(nodes))
            args = ex.args[2:end]
            if f isa KernelSpec && length(args) == length(inputs(f)) &&
                    !any(a -> a isa Expr && a.head in (:parameters, :kw, :...), args)
                for i in ReactiveKernels._kernel_metadata_inputs(f)
                    metadata_input(args[i])
                end
            end
        end
        foreach(kernel_metadata_inputs, ex.args)
    end
    foreach(kernel_metadata_inputs, values(nodes))
    for p in plan.array_parameters, dim in p.dims
        g = _level_pool_source(dim)
        g === nothing || push!(axes, g)
    end
    union!(required, axes)
    # A data-only plate column binds only for a bind-time slot (weights, a
    # scale, nu or zi, a dimension or index); otherwise preparation folds it.
    names = Set{Symbol}(nm for (nm, ex) in nodes
        if nm ∉ resps && !_constructed_endpoint_call(ex) &&
            ((_contains_module_call(ex) && !_is_plate_column_expr(ex)) ||
             nm in required) && dataonly(nm, Set{Symbol}()))
    bind_only || return names
    onlydata = union(raw, Set{Symbol}(nm for nm in keys(nodes)
        if dataonly(nm, Set{Symbol}())))
    return setdiff(names, _preparation_data_names(plan, nodes, raw, onlydata,
        names; bind_roots = axes))
end

# Whole-value data definitions consumed by a density factor or a
# parameter-dependent module call belong to preparation, whether lowering
# inlined them or retained them as assignments (notably beside declared
# arrays). They may return arbitrary Julia values; the generated data-only
# statements fold once.
# Keep every dependency needed by bind-time consumers at bind instead.
function _preparation_data_names(plan, nodes, raw, onlydata, names;
        bind_roots = Set{Symbol}())
    isempty(names) && return Set{Symbol}()
    _, wholedefs = _model_level_inputs(plan, raw)
    function dependencies!(found, nm; data_only = false)
        nm in found && return
        haskey(nodes, nm) || return
        data_only && nm ∉ onlydata && return
        push!(found, nm)
        for dep in _expr_value_symbols(nodes[nm])
            dependencies!(found, dep; data_only)
        end
    end
    runtime = Set{Symbol}()
    for (nm, ex) in nodes
        nm ∈ onlydata && continue
        # Base's arithmetic over a parameter (`s_eff = sigma * k`) is no
        # module call, as the bare operator it resolves was not: the data
        # it reads still binds.
        _contains_module_call(ex; arithmetic = false) || continue
        dependencies!(runtime, nm)
    end
    for factor in plan.factors
        for input in (factor.name, values(factor.args)...,
                _support_args(factor.support_override)...)
            # A vector factor's argument may be an expression over names.
            for name in _value_symbols(input)
                dependencies!(runtime, name)
            end
        end
    end
    prepared = intersect(names, wholedefs::Set{Symbol}, runtime)
    isempty(prepared) && return prepared

    # Any other structural slot can require a value during binding (prior
    # arguments, array dimensions, responses, matrices, ...). Follow its
    # dependencies as well as those of all remaining bind-time calls, so
    # a shared helper is never evaluated both at bind and at preparation.
    free = Set{Symbol}(keys(nodes))
    for f in fieldnames(StructuralPlan)
        f in (:assignments, :derived, :columns, :submodel_scopes,
            :cell_broadcasts, :factors, :conditioned, :frozen, :data_values, :draw_source, :documentation,
            :number_arguments, :observation_names) && continue
        _drop_held_names!(free, getfield(plan, f))
    end
    # Whole-value classification exempts `axes(M, d)` from observation
    # alignment, but resolving an array's shape still needs M at bind.
    for p in plan.array_parameters, d in p.dims
        _drop_held_names!(free, d)
    end
    # Binding validates every gather index against the array it reads.
    setdiff!(free, bind_roots)
    needed = Set{Symbol}()
    for nm in union(setdiff(Set{Symbol}(keys(nodes)), free), setdiff(names, prepared))
        dependencies!(needed, nm; data_only = true)
    end
    return setdiff!(prepared, needed)
end

_module_data_names(plan::StructuralPlan; unbound::Bool=false) =
    _structural_set(plan, (:module_data_names_of_columns, unbound)) do
        nodes = _defined_names(plan)
        raw = Set{Symbol}(k for k in keys(plan.columns) if k ∉ nodes)
        _module_data_names(plan, raw; unbound)
    end

"""In a bound plan: the module data definitions bound as columns."""
_bound_module_data_names(plan::StructuralPlan) =
    _structural_set(plan, (:bound_module_data_names,)) do
        Set{Symbol}(n for n in _module_data_names(plan) if haskey(plan.columns, n))
    end

"""Model-level data inputs of `plan`: raw columns of `raw` read only as
whole values. A read is whole inside an argument of an undotted module
call (`f(gx)`, at any depth) or of a built-in reduction (`mean(gx)`, as
`Statistics.mean(gx)`), as the gathered value of a gather
(`gx[g]`, `(b .* gx)[g]`), or anywhere in a definition whose every use is
whole (`scale = a .+ b .* gx` passed only to calls) — so naming a
subexpression never changes the verdict. Such a column has no observation
axis — any length or shape, like the model-level values computed from
it — and it neither anchors nor crosses `n_obs`. Any other read keeps a
column observation-aligned: a definition read outside those positions
(`gx .+ 1` in a predictor, `f.(gx)`, a gather index), or any
name an observation-bearing structural slot holds (new slots remain
fail-closed). Prior-only reads keep their declared latent domain.
Returns `(inputs, defs)`: the columns, and the
whole-context definitions (whose values may have any length too). Once per
structure: it reads the column names, never a column value."""
_model_level_inputs(plan::StructuralPlan, raw::AbstractSet{Symbol})::Tuple{Set{Symbol},Any} =
    _structural(() -> _uncached_model_level_inputs(plan, raw), plan,
        (:model_level_inputs, _names_id(plan, raw)))

function _uncached_model_level_inputs(plan::StructuralPlan, raw::AbstractSet{Symbol})
    # A column with no value consumer has no observation axis. Infer this
    # from the finished plan, where optimized matrix/predictor reads are
    # represented too, rather than from an intermediate definition table.
    unused = Set{Symbol}(raw)
    for f in fieldnames(StructuralPlan)
        f in (:columns, :n_obs, :roles, :submodel_scopes, :cell_broadcasts,
            :frozen, :data_values, :draw_source, :documentation,
            :number_arguments, :observation_names) && continue
        _drop_held_names!(unused, getfield(plan, f))
    end
    defs = Pair{Symbol,Any}[a.name => a.expr for a in plan.assignments]
    append!(defs, Pair{Symbol,Any}[d.name => d.expr for d in plan.derived])
    # A value matrix is a data-only definition, even when its hcat recipe
    # lives in the matrix table. Its consumers determine its observation
    # axis; construction reads the source columns whole. Keep this edge in
    # the same dependency analysis as ordinary data-only definitions.
    value_matrices = _value_design_matrix_names(plan)
    for m in plan.matrices
        m.name in value_matrices || continue
        push!(defs, m.name => Expr(:call, GlobalRef(Base, :hcat),
            (c for c in m.columns if c !== nothing)...))
    end
    # Scalar, declared-array and latent-plate prior arguments are model values.
    # Propagate that context through their definitions just as for a
    # module-call argument; their raw data have no observation axis.
    for ps in (plan.parameters, plan.factors, plan.array_parameters,
            plan.plate_parameters), p in ps
        push!(defs, Symbol(:_ppl_prior_input_, p.name) =>
            Expr(:tuple, values(p.args)..., _support_args(p.support_override)...))
        p.family === :external && _symbol_in(p.name, plan.conditioned) && push!(defs,
            Symbol(:_ppl_external_value_, p.name) =>
                Expr(:call, GlobalRef(Base, :identity), p.name))
    end
    for p in plan.factors
        push!(defs, Symbol(:_ppl_factor_input_, p.name) =>
            Expr(:call, GlobalRef(Base, :identity), p.name))
    end
    # Open densities receive ordinary whole values. Their explicit broadcast
    # has its own Julia axes, independent of a legacy response's row axis.
    for p in plan.external_observations
        push!(defs, Symbol(:_ppl_external_value_, p.name) =>
            Expr(:tuple, (Expr(:call, GlobalRef(Base, :identity), value)
                for value in (get(p.args, :observation, p.name), p.args.rhs))...))
    end
    # An array read only for a declared axis is a whole preparation input.
    # Its row count does not become an observation count. In contrast, a
    # grouping axis retains its existing alignment and level-code contract.
    for p in plan.array_parameters
        axes = filter(d -> _is_axis_dim(d) || _is_bound_extent_dim(d), p.dims)
        isempty(axes) || push!(defs, Symbol(:_ppl_axis_input_, p.name) =>
            Expr(:tuple, axes...))
    end
    # A latent plate's authored iterator likewise consumes its source as a
    # whole array. It sizes that latent block, independently of responses.
    for p in plan.plate_parameters
        p.range isa Union{Symbol,Expr} || continue
        # A data count is read whole too, as a declared array's extent is.
        push!(defs, Symbol(:_ppl_axis_input_, p.name) =>
            (_plate_count_range(p.range) ? Expr(:tuple, p.range.args[3]) : p.range))
    end
    # A level axis reads its source as one pool of values, whether keyed by
    # label (`levels(g)`) or by position (`1:length(levels(g)) - k`): `g`
    # may have any length, such as a per-group table beside the observations.
    for p in plan.array_parameters, (i, d) in enumerate(p.dims)
        g = _level_pool_source(d)
        g === nothing && continue
        push!(defs, Symbol(:_ppl_axis_input_, p.name, :_, i) =>
            Expr(:call, GlobalRef(Base, :identity), g))
    end
    for p in plan.vector_parameters
        push!(defs, Symbol(:_ppl_prior_input_, p.name) =>
            Expr(:tuple, values(p.args)...))
        p.extent_expr === nothing || push!(defs, Symbol(:_ppl_extent_input_, p.name) =>
            p.extent_expr)
    end
    for s in plan.scans
        exprs = Any[s.hi]
        for st in (s.setup..., s.step...)
            append!(exprs, _scan_reads(st))
        end
        push!(defs, Symbol(:_ppl_scan_input_, s.label) => Expr(:tuple, exprs...))
    end
    # A joint cell latent's shared arguments (`c[i] ~ F(n, alpha)` with
    # `alpha` read whole) are one value for every index: each cell closes
    # over it, and the host transforms evaluate it once
    # (`_cell_geometry_frame`). Like a prior's arguments they are model
    # values, never observation rows.
    for (site, g) in plan.cell_geometries
        shared = Any[last(a) for a in g.arguments if first(a) === :shared]
        append!(shared, (last(last(k)) for k in g.keywords if first(last(k)) === :shared))
        push!(defs, Symbol(:_ppl_cell_geometry_input_, site) => Expr(:tuple, shared...))
    end
    for r in plan.responses
        r.family === MixtureFam &&
            r.mixture_weights isa Union{Symbol,MixtureWeightValue} || continue
        name = r.mixture_weights isa Symbol ? r.mixture_weights : r.mixture_weights.name
        push!(defs, Symbol(:_ppl_weights_input_, r.label) =>
            Expr(:call, GlobalRef(Base, :identity), name))
    end
    # A shared graph-law keyword is one value, independently of response
    # axes. Follow the predictor nodes introduced for its authored expression.
    # Other row consumers can still pin any of these names below.
    shared_keywords = Any[value for r in plan.responses for value in _mixture_shared_keywords(r)]
    keyword_predictors = _shared_keyword_predictor_definitions(plan, raw, defs, shared_keywords)
    append!(defs, keyword_predictors)
    keyword_predictor_names = Set{Symbol}(first.(keyword_predictors))
    for (index, value) in enumerate(shared_keywords)
        push!(defs, Symbol(:_ppl_shared_keyword_, index) =>
            Expr(:call, GlobalRef(Base, :identity), value))
    end
    for r in plan.responses
        _is_ordered_family(r.family) && r.thresholds isa Symbol || continue
        push!(defs, Symbol(:_ppl_threshold_input_, r.label) =>
            Expr(:call, GlobalRef(Base, :identity), r.thresholds))
    end
    _has_observation_axis(plan) || return Set{Symbol}(raw), Set{Symbol}(first.(defs))

    # Whole-context definitions can exist without raw data dependencies
    # (for example collected literal indices selecting a sampled vector).
    # Their actual consumers still determine the context below.
    free = union(Set{Symbol}(raw), Set{Symbol}(first(d) for d in defs))
    named = copy(free)
    for f in fieldnames(StructuralPlan)
        f in (:assignments, :derived, :columns, :n_obs, :roles,
            :submodel_scopes, :frozen, :data_values, :draw_source, :documentation,
            :number_arguments, :observation_names) && continue
        if f === :parameters
            for p in plan.parameters
                p.family === :external && p.name in plan.conditioned && continue
                delete!(free, p.name)
            end
        elseif f in (:external_observations, :cell_broadcasts, :nested_broadcasts, :factors, :conditioned)
            continue
        elseif f === :vector_parameters
            for p in plan.vector_parameters
                delete!(free, p.name)
            end
        elseif f === :scans
            # Raw scan reads are model values indexed inside the retained loop.
            # Other uses (response columns, affine columns) still pin their axis.
            continue
        elseif f === :plate_parameters
            for p in plan.plate_parameters
                # The iterator and prior inputs belong to this latent domain.
                # Other uses, including likelihood reads, still pin their
                # usual observation alignment in the same dependency analysis.
                delete!(free, p.name)
            end
        elseif f === :array_parameters
            for p in plan.array_parameters
                delete!(free, p.name)
                _drop_held_names!(free, filter(d -> !_is_axis_dim(d) &&
                    !_is_bound_extent_dim(d) &&
                    _level_pool_source(d) === nothing, p.dims))
            end
        elseif f === :cell_geometries
            # Its shared arguments are whole inputs above, and its geometry's
            # shape expressions are read through `g.shapes`. Its values,
            # per-index argument columns, shapes, offsets and cell terms
            # remain nodes.
            for g in values(plan.cell_geometries)
                _drop_held_names!(free, (g.name, g.shapes, g.offsets, g.logjac, g.prior))
                for a in (g.arguments..., (last(k) for k in g.keywords)...)
                    first(a) === :cells && _drop_held_names!(free, last(a))
                end
            end
        elseif f === :responses
            for r in plan.responses
                _drop_held_names!(free, _observation_fields(r))
            end
        elseif f === :predictors
            for p in plan.predictors
                p.name in keyword_predictor_names || _drop_held_names!(free, p)
            end
        elseif f === :matrices
            # Affine matrices retain their row contract. Value-matrix
            # recipes are definitions above, not observation consumers.
            for m in plan.matrices
                m.name in value_matrices || _drop_held_names!(free, m)
            end
        else
            _drop_held_names!(free, getfield(plan, f))
        end
    end
    held = setdiff!(named, free)
    inputs, ctx = _whole_value_reads(defs, raw, held;
        matrices = _product_matrix_names(plan, raw, value_matrices))
    return union!(setdiff!(inputs, held), unused), ctx
end

# The dependency graph of predictors reached by shared graph-law keywords.
# Predictor records normally pin their columns to an observation axis. For
# these nodes, defer that decision to their actual consumers instead. A row
# use pins the predictor name and propagates through the same definitions.
function _shared_keyword_predictor_definitions(plan, raw, defs, values)
    predictors = Dict(p.name => p for p in plan.predictors)
    candidates = union(Set{Symbol}(raw), Set{Symbol}(first.(defs)), Set{Symbol}(keys(predictors)))
    pending = Symbol[name for value in values for name in _value_symbols(value)]
    seen = Set{Symbol}()
    result = Pair{Symbol,Any}[]
    while !isempty(pending)
        name = pop!(pending)
        name in seen && continue
        push!(seen, name)
        haskey(predictors, name) || continue
        free = copy(candidates)
        _drop_held_names!(free, predictors[name])
        reads = sort!(collect(setdiff(candidates, free, Set{Symbol}([name]))))
        # A block is a dependency-only expression: its leaves inherit the
        # consumer's context, unlike a tuple, which reads each leaf whole.
        push!(result, name => Expr(:block, reads...))
        append!(pending, reads)
    end
    return result
end

# Names that can hold the matrix of a product `M * v` in a finished plan:
# bound data, design and value matrices, and definitions computed from data
# alone (`X = hcat(x1, x2)`, a basis matrix a module call returns).
function _product_matrix_names(plan::StructuralPlan, raw::AbstractSet{Symbol},
        value_matrices::AbstractSet{Symbol})
    out = union(Set{Symbol}(raw), value_matrices,
        Set{Symbol}(m.name for m in plan.matrices))
    detmap = Dict{Symbol,Any}(d.name => d.expr for d in _definitions(plan))
    for (nm, ex) in detmap
        !isempty(_value_symbols(ex)) && _data_only(ex, raw, detmap) &&
            push!(out, nm)
    end
    return out
end

"""Whole-value reads over `defs` (`name => expr`): the columns of `raw`
read only as whole values, and the whole-context definitions — every use
a whole read or inside another whole-context definition (the greatest
fixpoint), none of them in `pinned`. `matrices` names the values that can
be the matrix of a product (`_matrix_product_operand`)."""
function _whole_value_reads(defs, raw::AbstractSet{Symbol},
        pinned::AbstractSet{Symbol}; matrices::AbstractSet{Symbol} = raw)
    names = Set{Symbol}(first(d) for d in defs)
    known = union(Set{Symbol}(raw), names)
    matrices = _product_matrix_closure(defs, matrices)
    reads = Dict{Symbol,Tuple{Set{Symbol},Set{Symbol}}}()
    for (nm, ex) in defs
        w, p = Set{Symbol}(), Set{Symbol}()
        _classify_reads!(w, p, ex, known, false; matrices)
        reads[nm] = (w, p)
    end
    ctx = setdiff(names, pinned)
    changed = true
    while changed
        changed = false
        for (nm, (_, p)) in reads
            nm in ctx && continue
            for d in p
                d in ctx || continue
                delete!(ctx, d)
                changed = true
            end
        end
    end
    inputs = Set{Symbol}()
    aligned = Set{Symbol}()
    for (nm, (w, p)) in reads
        union!(inputs, intersect(w, raw))
        union!(nm in ctx ? inputs : aligned, intersect(p, raw))
    end
    return setdiff!(inputs, aligned), ctx
end

"""In a bound plan: `(inputs, defs)` of [`_model_level_inputs`](@ref)."""
_bound_model_level_inputs(plan::StructuralPlan) = _structural(
    () -> _uncached_bound_model_level_inputs(plan), plan, (:bound_model_level_inputs,))
# Its inputs, shared: callers only test membership.
_bound_model_level_input_set(plan::StructuralPlan) = _structural(
    () -> first(_bound_model_level_inputs(plan)), plan,
    (:bound_model_level_input_set,); fresh = false)

function _uncached_bound_model_level_inputs(plan::StructuralPlan)
    nodes = union(Set{Symbol}(a.name for a in plan.assignments),
        Set{Symbol}(d.name for d in plan.derived))
    inputs, definitions = _model_level_inputs(plan,
        Set{Symbol}(k for k in keys(plan.columns) if k ∉ nodes))
    return union(inputs, Set(_conditioned_input(n) for n in _conditioned_inputs(plan))), definitions
end

_conditioned_input(name::Symbol) = Symbol("_rkppl_conditioned_", name)
# A conditioned definition keeps its graph value. Only sampled declarations
# need caller-supplied constrained values and their internal input aliases.
_conditioned_inputs(plan::StructuralPlan) =
    setdiff(plan.conditioned, Set(p.name for p in plan.factors))
_has_observation_axis(plan) = !isempty(plan.responses) ||
    any(p -> p.range === nothing, plan.plate_parameters) ||
    any(s -> !_scan_length_bound(plan, s), plan.scans)
# A scan takes the observation axis only for the historical unsupplied length
# name (`_scan_length`); a literal or bound length is its own.
_scan_length_bound(plan, s::ScanSpec) = s.hi isa Int || haskey(plan.columns, s.hi)

# Reads of `raw` names in `ex` (the reads `_expr_value_symbols` sees):
# inside a tuple field or an argument of an undotted module call into
# `whole`, anywhere else into `per_obs`. The vector of a matrix product `M * v`, with `M`
# one of `matrices` (`_matrix_product_operand`), is a whole read too, and
# so is the argument of a built-in reduction: `mean(x_fit)` reads the whole
# array, exactly as the qualified `Statistics.mean(x_fit)` does.
function _classify_reads!(whole::Set{Symbol}, per_obs::Set{Symbol}, ex,
        raw::AbstractSet{Symbol}, inside::Bool;
        matrices::AbstractSet{Symbol} = _NO_MATRIX_OPERANDS)
    visit(a, context) = _classify_reads!(whole, per_obs, a, raw, context;
        matrices)
    if ex isa Symbol
        ex in raw && push!(inside ? whole : per_obs, ex)
    elseif ex isa Expr
        if _is_plate_column_call(ex) && _plate_column_axis(ex) !== nothing
            axis = _plate_column_axis(ex)
            for a in ex.args[3:end]
                visit(a, a !== axis)
            end
        elseif ex.head === :call && length(ex.args) == 3 &&
                ex.args[1] === :_ppl_codes
            visit(ex.args[2], inside)
            visit(ex.args[3], true)
        elseif ex.head === :call && length(ex.args) == 5 &&
                ex.args[1] === :_ppl_axis_codes
            # A cell's read of a definition `X` by the column `g`
            # (`_ppl_axis_codes(g, X, j, n)`): `g` has the cell's rows; X is
            # consulted for its axes and read whole, as the cell reads it.
            visit(ex.args[2], inside)
            visit(ex.args[3], true)
        elseif _is_plate_column_expr(ex)
            # An explicit iterator owns the plate's lane axis. Zipped local
            # columns have one value per lane, independently of response
            # rows, just like values captured whole by the cell. An implicit
            # observation plate still inherits its consumer's row context.
            lane_context = inside || _selected_plate_indices(ex) !== nothing ||
                _level_plate_axis(ex) !== nothing
            for a in ex.args[1].args[2:end]
                visit(a, lane_context)
            end
            # The cell reads each value it closes over whole.
            for a in _plate_column_captures(ex)
                visit(a, true)
            end
        elseif ex.head === :kw && length(ex.args) == 2
            visit(ex.args[2], inside)
        elseif ex.head === :tuple
            for a in ex.args
                visit(_tuple_field_value(a), true)
            end
        elseif ex.head === :call && length(ex.args) == 3 &&
                ex.args[1] === :* && _matrix_product_operand(ex.args[2], matrices)
            # As in Julia, `M * v` contracts `v` with the columns of the
            # matrix `M`: `v` has their length, never the observation axis
            # (`X * (spd .* z)` with `spd` read from one value per column).
            # The matrix keeps the surrounding context.
            visit(ex.args[2], inside)
            visit(ex.args[3], true)
        elseif ex.head === :call
            constructed = _constructed_endpoint_call(ex)
            inner = inside || (!isempty(ex.args) && (ex.args[1] isa GlobalRef ||
                constructed || _symbol_in(ex.args[1], REDUCTION_FNS)))
            if constructed
                for a in ex.args[1].args[1].args[2:end]
                    visit(a, true)
                end
            end
            for a in ex.args[2:end]
                visit(a, inner)
            end
        elseif _is_dotted_call(ex)
            for a in ex.args[2].args
                visit(a, inside)
            end
        elseif ex.head === :ref && length(ex.args) == 2
            # A gather `v[c]` takes the gathered value whole; its index
            # keeps the surrounding context.
            visit(ex.args[1], true)
            visit(ex.args[2], inside)
        else
            for a in ex.args
                visit(a, inside)
            end
        end
    end
    return nothing
end

# The matrix of a product `M * v`: a name that can hold a matrix (bound
# data, a data matrix the model computes, an `hcat` value) or an inline
# `hcat`. A data name whose value is a vector or a number still reads
# Julia's meaning there: `x * v` is valid only for a scalar `v`, whose
# reads have no observation axis either.
const _NO_MATRIX_OPERANDS = Set{Symbol}()
_matrix_product_operand(ex::Symbol, matrices::AbstractSet{Symbol}) = ex in matrices
# An inline `hcat`, or Julia arithmetic over a value that can hold a matrix:
# `(c .* r) .* U` and `1 ./ (1 .+ D)` keep `U`'s and `D`'s columns, so
# `((c .* r) .* U) * w` contracts `w` with them exactly as `U * w` does.
function _matrix_product_operand(ex::Expr, matrices::AbstractSet{Symbol})
    if ex.head === :call && length(ex.args) > 1
        fn = ex.args[1]
        (fn === :hcat || fn === GlobalRef(Base, :hcat)) && return true
        _symbol_in(fn, ELEMENTWISE_OPS) || _symbol_in(fn, (:+, :-, :*, :/)) || return false
        return any(a -> _matrix_product_operand(a, matrices), ex.args[2:end])
    elseif _is_dotted_call(ex)
        return any(a -> _matrix_product_operand(a, matrices), ex.args[2].args)
    elseif ex.head === Symbol("'") && length(ex.args) == 1
        return _matrix_product_operand(ex.args[1], matrices)
    end
    return false
end
_matrix_product_operand(_, ::AbstractSet{Symbol}) = false

# `matrices` plus every definition among `defs` (`name => expr`) whose value
# can hold a matrix by the rule above (`D = (c .* r) .* U`), so naming the
# matrix of a product never changes how its vector is read.
function _product_matrix_closure(defs, matrices::AbstractSet{Symbol})
    out = Set{Symbol}(matrices)
    changed = true
    while changed
        changed = false
        for (nm, ex) in defs
            _symbol_in(nm, out) && continue
            _matrix_product_operand(ex, out) || continue
            push!(out, nm)
            changed = true
        end
    end
    return out
end

# Drop from `out` every Symbol `x` holds, at any depth.
_drop_held_names!(out::Set{Symbol}, x::Symbol) = (delete!(out, x); nothing)
# A `GlobalRef` names a module function (a composed tree's dotted map),
# never a model name; its binding is cyclic, so the struct walk below
# must not enter it.
_drop_held_names!(::Set{Symbol},
    ::Union{Number,AbstractString,Function,Module,Type,GlobalRef,
        AbstractArray{<:Number}}) =
    nothing
function _drop_held_names!(out::Set{Symbol},
        x::Union{AbstractArray,Tuple,NamedTuple,AbstractSet})
    for v in x
        isempty(out) && return nothing
        _drop_held_names!(out, v)
    end
    return nothing
end
function _drop_held_names!(out::Set{Symbol}, x::AbstractDict)
    for (k, v) in x
        isempty(out) && return nothing
        _drop_held_names!(out, k)
        _drop_held_names!(out, v)
    end
    return nothing
end
function _drop_held_names!(out::Set{Symbol}, x::Expr)
    # A code vector aligns the first column to a whole label pool. The
    # pool's length is a parameter axis, never an observation row count.
    if x.head === :call && length(x.args) == 3 && x.args[1] === :_ppl_codes
        _drop_held_names!(out, x.args[2])
        return nothing
    end
    for a in x.args
        x.head === :tuple && (a = _tuple_field_value(a))
        _drop_held_names!(out, a)
    end
    return nothing
end
_drop_held_names!(::Set{Symbol}, ::SubmodelScope) = nothing
# Sizing an innovation by a matrix axis reads its shape, not one value
# per observation. Other array fields still pin their ordinary readers.
function _drop_held_names!(out::Set{Symbol}, p::ArrayParameter)
    for f in fieldnames(ArrayParameter)
        if f === :dims
            for d in p.dims
                (_is_axis_dim(d) || _is_bound_extent_dim(d) ||
                    _level_pool_source(d) !== nothing) ||
                    _drop_held_names!(out, d)
            end
        else
            _drop_held_names!(out, getfield(p, f))
        end
    end
    return nothing
end
function _drop_held_names!(out::Set{Symbol}, x::T) where {T}
    isstructtype(T) || return nothing
    for f in fieldnames(T)
        isempty(out) && return nothing
        isdefined(x, f) && _drop_held_names!(out, getfield(x, f))
    end
    return nothing
end

# The `_bound_value` inputs a plan reads, wherever lowering moved their
# definitions (a definition used only in a predictor is inlined there).
# Once per structure: it reads no column.
_bound_value_inputs(plan::StructuralPlan) = _structural_set(
    () -> _uncached_bound_value_inputs(plan), plan, (:bound_value_inputs,);
    columns = :none)

function _uncached_bound_value_inputs(plan::StructuralPlan)
    found = Set{Symbol}()
    seen = Base.IdSet{Any}()
    for f in fieldnames(StructuralPlan)
        f in (:columns, :submodel_scopes, :frozen, :data_values, :draw_source, :documentation,
            :number_arguments, :observation_names) && continue
        _collect_bound_value_inputs!(found, getfield(plan, f), seen)
    end
    return found
end
function _collect_bound_value_inputs!(found, x::Expr, seen)
    if _is_bound_value_call(x) && x.args[2] isa Symbol
        push!(found, x.args[2])
    end
    for a in x.args
        _collect_bound_value_inputs!(found, a, seen)
    end
    return nothing
end
function _collect_bound_value_inputs!(found,
        x::Union{AbstractArray,Tuple,NamedTuple,AbstractSet,AbstractDict},
        seen)
    eltype(x) <: Union{Number,Symbol,AbstractString} && return nothing
    x in seen && return nothing
    push!(seen, x)
    for v in (x isa AbstractDict ? values(x) : x)
        _collect_bound_value_inputs!(found, v, seen)
    end
    return nothing
end
# Plan records (specs, terms, priors): walk their fields.
const _PLAN_RECORD_MODULE = @__MODULE__
function _collect_bound_value_inputs!(found, x::T, seen) where {T}
    (isstructtype(T) && parentmodule(T) === _PLAN_RECORD_MODULE) ||
        return nothing
    x in seen && return nothing
    push!(seen, x)
    for f in fieldnames(T)
        isdefined(x, f) &&
            _collect_bound_value_inputs!(found, getfield(x, f), seen)
    end
    return nothing
end

# Route each caller value lowered as a scalar definition to its input name
# (the caller passes `s`; the plan reads `_rkppl_value_s`).
function _route_bound_values!(plan::StructuralPlan,
        columns::Dict{Symbol,ColumnData})
    for input in _bound_value_inputs(plan)
        haskey(columns, input) && continue
        name = Symbol(chopprefix(String(input), "_rkppl_value_"))
        haskey(columns, name) || throw(ContractValidationError(
            "[bind] data value $name is missing (the model reads it as a " *
            "model-level value)"))
        columns[input] = pop!(columns, name)
    end
    return columns
end

# Data an undotted constructor reads as an argument is a number at every
# binding (`plan.number_arguments`): the constructor is one distribution,
# whatever values the plan was lowered beside. A value lowering routed
# through `_bound_value` is read at its input.
function _check_number_arguments(plan::StructuralPlan, columns::AbstractDict{Symbol})
    for (name, refusal) in plan.number_arguments
        input = _bound_value_input(name)
        value = haskey(columns, input) ? columns[input] :
            haskey(columns, name) ? columns[name] : continue
        value isa Number || throw(ContractValidationError(
            "[bind] $refusal ($name is bound to $(summary(value)))"))
    end
    return nothing
end

# A response bound to a number is one observation (`y .~ Normal.(mu, s)`
# with a scalar `y`, as in Julia): it binds as a one-entry vector, whatever
# law observes it (`y .~ LogDensity.(f, mu)` too).
function _scalar_responses_as_observations!(plan::StructuralPlan,
        columns::Dict{Symbol,ColumnData})
    # An undotted caller-owned observation reads its value whole.
    observed = Symbol[]
    for p in plan.external_observations
        p.args.broadcast && append!(observed, _external_observation_names(p))
    end
    for r in plan.responses
        push!(observed, r.response, r.count_columns..., r.extra_responses...)
    end
    for nm in observed
        v = get(columns, nm, nothing)
        v isa Number && (columns[nm] = [v])
    end
    return columns
end

function _materialize_module_data!(plan::StructuralPlan,
        columns::Dict{Symbol,ColumnData}; already = Set{Symbol}(),
        frozen::NamedTuple = (;))
    names = setdiff(_module_data_names(plan, Set{Symbol}(keys(columns))), already)
    isempty(names) && return names
    for nm in sort!(collect(names))
        haskey(columns, nm) && throw(ContractValidationError(
            "[bind] column $nm is computed by the model (`$nm = ...` calls " *
            "a module function on data) — drop it from bind_data"))
    end
    names = setdiff(_module_data_names(plan, Set{Symbol}(keys(columns));
        bind_only = true), already)
    isempty(names) && return names
    exprs, vector_defs = _definition_exprs(plan)
    # A frozen definition has its value: every definition reading it reads
    # that value, and nothing it reads is evaluated for it.
    memo = plan.data_values === nothing ? Dict{Symbol,Any}() : plan.data_values.values
    merge!(memo, pairs(frozen))
    lookup = _definition_lookup(plan, columns, exprs, vector_defs, memo)
    absent = _absent_definition_sources(plan, columns; supplied = keys(frozen))
    # A private observation-argument producer asks its missing-value guard
    # for the selected rows before evaluating its own expression. Materialize
    # the range's data definitions first, independently of their names.
    range_inputs = Set{Symbol}()
    for r in plan.responses
        r.range isa Expr && union!(range_inputs, _expr_value_symbols(r.range.args[2]))
    end
    for nm in sort!(collect(names); by = nm -> (nm ∉ range_inputs, nm))
        source = get(absent, nm, nothing)
        v = try
            haskey(frozen, nm) ? frozen[nm] :
            source === nothing ? lookup(nm) :
                _absent_definition_value(nm, source, exprs, vector_defs, plan,
                    columns; frozen)
        catch e
            e isa ContractValidationError && rethrow()
            _selected_column_bounds(exprs, nm, e)
            throw(ContractValidationError(
                "[bind] data definition $nm failed to evaluate: " *
                sprint(showerror, e)))
        end
        what = haskey(frozen, nm) ? "its frozen value is" : "evaluated to"
        if nm in vector_defs
            v isa Number || v isa AbstractArray ||
                throw(ContractValidationError(
                "[bind] data definition $nm is read per observation (an " *
                "operand with Julia broadcast axes) but $what $(summary(v))"))
        else
            # Other Julia values stay graph assignments, where preparation
            # can fold them without imposing a column type.
            v isa ColumnData || continue
        end
        columns[nm] = _bound_column_value(v)
        memo[nm] = columns[nm]
    end
    return names
end

# The value a data definition binds as a column. Dense storage retains every
# observation operand's rank and axes. An `Array` is dense already, and no step
# writes a bound value. A sparse value keeps its axes too, and its stored
# entries are structure a cell reads through (`L * eta`, RK's
# `_cell_sparse_products`).
_bound_column_value(v) = v isa _Absent || v isa Array ||
        ReactiveKernels._cell_sparse_type(typeof(v)) ? v :
    v isa AbstractVector ? collect(v) : v isa AbstractArray ? Array(v) : v

# The definitions of `plan` by name, and the names of its derived (per
# observation) ones. Once per structure (shared: callers only read them).
_definition_exprs(plan::StructuralPlan) =
    _structural(plan, (:definition_exprs,); columns = :none, fresh = false) do
        exprs = Dict{Symbol,Any}(a.name => a.expr for a in plan.assignments)
        for d in plan.derived
            exprs[d.name] = d.expr
        end
        exprs, Set{Symbol}(d.name for d in plan.derived)
    end

# Plain-Julia evaluation of data-only definitions over `columns`: each name
# evaluates once (`memo`, which may start with values already known), and
# identical module calls share one evaluation (`(Xf, Zp) = f(x)` reads
# `f(x)` twice): within one evaluation every name has one value.
function _definition_lookup(plan::StructuralPlan, columns::AbstractDict, exprs,
        vector_defs, memo::Dict{Symbol,Any} = _definition_memo(plan))
    calls = Dict{Any,Any}()
    function read(nm::Symbol)
        haskey(memo, nm) && return memo[nm]
        haskey(columns, nm) && return columns[nm]
        haskey(exprs, nm) || throw(ContractValidationError(
            "[bind] data definition reads $nm, which is not bound data"))
        # A derived definition evaluated here gets its missing-observation
        # guard now, when the responses it reads are bound. Guarding every
        # derived definition up front read a response that is itself a data
        # definition before it was materialized.
        ex = nm in vector_defs ?
            _guard_missing_observation_argument(nm, exprs[nm], plan, columns) : exprs[nm]
        value = _eval_value_expr(ex, lookup, nm; calls,
            kernels = spec -> _prepared_kernel(plan, spec))
        # Only a rewritten private observation argument owns this guarded
        # result. Promote its numeric storage after lazy cell evaluation;
        # supplied columns, frozen values and other definitions keep theirs.
        memo[nm] = ex === exprs[nm] ? value : _concrete_guarded_numeric_storage(value)
        return memo[nm]
    end
    function lookup(nm::Symbol)
        plan.data_values !== nothing && memo === plan.data_values.values &&
            return lock(() -> read(nm), plan.data_values.lock)
        read(nm)
    end
    return lookup
end

# Data definitions reading an absent value, directly or through other
# definitions, mapped to the absent observation they read: the first absent
# name in the definition's read order. The order is the structure's; only
# which names are absent is data. A `supplied` definition (a frozen value)
# reads nothing.
function _absent_definition_sources(plan::StructuralPlan, columns::AbstractDict;
        supplied = ())
    sources = Dict{Symbol,Symbol}()
    absent = Set{Symbol}(k for (k, v) in columns if v isa _Absent)
    isempty(absent) && return sources
    for (nm, first_absent) in _first_absent_reads(plan, absent, _sorted_names(supplied))
        sources[nm] = _absent_source(columns[first_absent::Symbol])
    end
    return sources
end

# Each definition reading one of the `absent` names, directly or through
# other definitions (never past a `supplied` one), mapped to the first it
# reads. Once per structure and set of absent names.
_first_absent_reads(plan::StructuralPlan, absent::AbstractSet{Symbol},
        supplied::Tuple = ()) =
    _structural(plan, (:first_absent_reads, _names_id(plan, absent), supplied...);
            columns = :none, fresh = false) do
        reads = Pair{Symbol,Symbol}[]
        for (nm, order) in _definition_read_orders(plan, supplied)
            i = findfirst(in(absent), order)
            i === nothing || push!(reads, nm => order[i])
        end
        reads
    end

# Each definition's name, then the names it reads, each followed by what
# that name reads in turn (depth first, every name once), never past a
# `supplied` name. Once per structure.
_definition_read_orders(plan::StructuralPlan, supplied::Tuple = ()) =
    _structural(plan, (:definition_read_orders, supplied...); columns = :none,
            fresh = false) do
        exprs, _ = _definition_exprs(plan)
        function visit!(order, seen, nm)
            nm in seen && return order
            push!(seen, nm)
            push!(order, nm)
            (haskey(exprs, nm) && nm ∉ supplied) || return order
            for s in _definition_reads(exprs[nm])
                visit!(order, seen, s)
            end
            return order
        end
        Dict(nm => visit!(Symbol[], Set{Symbol}(), nm) for nm in keys(exprs))
    end

# An absent definition's stand-in. Its type and shape are those the
# definition computes from values of the absent observation's type and
# shape (ones): the program reads only those. The values themselves are
# discarded, and no query binds this input. A frozen definition reads as
# its value.
function _absent_definition_value(nm::Symbol, source::Symbol, exprs, vector_defs,
        plan::StructuralPlan, columns::AbstractDict; frozen::NamedTuple = (;))
    function surrogate(v::_AbsentArray)
        v.elements === nothing && return ones(eltype(v), v.dims)
        out = Array{eltype(v)}(undef, v.dims)
        for i in eachindex(out)
            out[i] = surrogate(_frozen_input_stub(v.name, v.elements[i]))
        end
        return out
    end
    surrogate(v::_AbsentNumber{T}) where {T} = one(T)
    surrogate(v) = v
    memo = Dict{Symbol,Any}(pairs(frozen))
    calls = Dict{Any,Any}()
    function lookup(s::Symbol)
        haskey(memo, s) && return memo[s]
        haskey(columns, s) && return surrogate(columns[s])
        haskey(exprs, s) || throw(ContractValidationError(
            "[bind] data definition reads $s, which is not bound data"))
        return memo[s] = _eval_value_expr(exprs[s], lookup, s; calls)
    end
    v = try
        lookup(nm)
    catch e
        throw(ContractValidationError("[bind] data definition $nm reads " *
            "`$source`, which this binding leaves absent, and its value's " *
            "type and shape cannot be determined without `$source`'s values: " *
            sprint(showerror, e) * ". Supply `$source`."))
    end
    v isa Real && return _AbsentNumber{typeof(v)}(source)
    v isa AbstractArray && return _frozen_input_stub(source, _frozen_input_info(v))
    return v
end

# Value matrices (`_value_design_matrix_names`): each binds under
# its name as `Float64.(hcat(...))` of its bound columns, a ones column at
# the intercept `ones(length(x))` (the design-matrix meaning).
function _materialize_value_matrices!(plan::StructuralPlan,
        columns::Dict{Symbol,ColumnData})
    names = _value_design_matrix_names(plan)
    isempty(names) && return names
    for m in plan.matrices
        m.name in names || continue
        haskey(columns, m.name) && throw(ContractValidationError(
            "[bind] column $(m.name) is computed by the model " *
            "(`$(m.name) = hcat(...)`) — drop it from bind_data"))
        datacols = Symbol[c for c in m.columns if c !== nothing]
        isempty(datacols) && throw(ContractValidationError(
            "[bind] matrix $(m.name) has no data column to size its " *
            "intercept"))
        for c in datacols
            haskey(columns, c) || throw(ContractValidationError(
                "[bind] matrix $(m.name) reads column $c, which is not " *
                "bound"))
            columns[c] isa AbstractVector || throw(ContractValidationError(
                "[bind] matrix $(m.name): column $c must be a vector, got " *
                "$(summary(columns[c]))"))
        end
        columns[m.name] = _value_matrix(m, c -> columns[c])
    end
    return names
end

# One value matrix over the values `column(c)` of its data columns.
function _value_matrix(m::DesignMatrix, column)
    n = length(column(first(c for c in m.columns if c !== nothing)))
    parts = [c === nothing ? ones(n) : column(c) for c in m.columns]
    return try
        Float64.(hcat(parts...))
    catch e
        throw(ContractValidationError("[bind] matrix $(m.name) = " *
            "hcat(...) failed: " * sprint(showerror, e)))
    end
end

# Plain-Julia evaluation of a resolved definition expression (functions as
# values): module calls through their `GlobalRef`s, built-in vocabulary
# heads through the generated-model scope — the bindings the kernel uses.
function _eval_value_expr(ex, lookup, label; calls = nothing, kernels = nothing)
    # An array is a value lowering already folded (a literal concentration
    # in `length([1.0, 1.0])`); like any Julia constant it evaluates to itself.
    ex isa Union{Number,String,Char,AbstractArray} && return ex
    ex isa QuoteNode && return ex.value
    ex isa GlobalRef && return getglobal(ex.mod, ex.name)
    # A bare `:` is Julia's whole-axis index (`X[:, 1]`), never a name.
    ex === :(:) && return Colon()
    ex isa Symbol && return lookup(ex)
    ex isa Expr || throw(ContractValidationError(
        "[bind] $label: unsupported literal $(repr(ex))"))
    _is_plate_column_expr(ex) && return _eval_plate_column(ex, lookup, label)
    ev(a) = _eval_value_expr(a, lookup, label; calls, kernels)
    h = ex.head
    cached = h === :call && calls !== nothing &&
        ex.args[1] isa Union{GlobalRef,ReactiveKernels.KernelSpec}
    cached && haskey(calls, ex) && return calls[ex]
    if h === :call
        f = _eval_callee(ex.args[1], label)
        pos = Any[]
        kws = Pair{Symbol,Any}[]
        for a in ex.args[2:end]
            if a isa Expr && a.head === :parameters
                for p in a.args
                    if p isa Expr && p.head === :kw
                        push!(kws, p.args[1] => ev(p.args[2]))
                    elseif p isa Symbol
                        push!(kws, p => lookup(p))
                    else
                        throw(ContractValidationError(
                            "[bind] $label: unsupported keyword form $(repr(p))"))
                    end
                end
            elseif a isa Expr && a.head === :kw
                push!(kws, a.args[1] => ev(a.args[2]))
            else
                push!(pos, ev(a))
            end
        end
        # A kernel called positionally runs `prepare(f)`: `kernels` prepares
        # it once, where the caller keeps it (`spec(args...)` prepares anew).
        kernels !== nothing && f isa ReactiveKernels.KernelSpec && isempty(kws) &&
            !isempty(pos) && (f = kernels(f))
        # `invokelatest`: the model module's functions may postdate the
        # caller's world (bind_data is callable from any world).
        v = Base.invokelatest(f, pos...; kws...)
        cached && (calls[ex] = v)
        return v
    elseif h === :. && length(ex.args) == 2 && ex.args[2] isa Expr &&
            ex.args[2].head === :tuple
        f = _eval_callee(ex.args[1], label)
        return Base.invokelatest(broadcast, f, map(ev, ex.args[2].args)...)
    elseif h === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        # Geometry hooks return authored AST, before model lowering rewrites
        # property reads to calls. Preserve Julia's getproperty dispatch here
        # too; the quoted property name is not a bound-data dependency.
        return Base.invokelatest(getproperty, ev(ex.args[1]), ex.args[2].value)
    elseif h === :ref
        a = ev(ex.args[1])
        n = length(ex.args) - 1
        return getindex(a, (ev(_endpoints_of(i, a, d, n))
            for (d, i) in enumerate(ex.args[2:end]))...)
    elseif h === :vect
        return Base.vect(map(ev, ex.args)...)
    elseif h === :tuple
        fields = _named_tuple_fields(ex)
        fields === nothing && return Tuple(map(ev, ex.args))
        return NamedTuple{Tuple(first.(fields))}(Tuple(ev(last(f)) for f in fields))
    elseif h === :if || h === :elseif
        # Lazy, as Julia's: only the selected arm runs.
        ev(ex.args[1]) && return ev(ex.args[2])
        return length(ex.args) == 3 ? ev(ex.args[3]) : nothing
    elseif h === :&&
        return ev(ex.args[1]) && ev(ex.args[2])
    elseif h === :||
        return ev(ex.args[1]) || ev(ex.args[2])
    elseif h === :block
        return _eval_value_block(ex, lookup, label; calls, kernels)
    elseif h === :curly
        return _eval_type_application(ex, ev)
    end
    throw(ContractValidationError(
        "[bind] $label: unsupported expression head $h in a data definition"))
end

# Index `i` at position `d` of `n` into the value `a`, with Julia's `end` and
# `begin` as `a`'s last and first index there (along all of `a` for a single
# index): `levels(g)[2:end]` is `levels(g)[2:lastindex(levels(g))]`. A nested
# index has its own.
function _endpoints_of(i, a, d::Int, n::Int)
    i === :end && return n == 1 ? lastindex(a) : lastindex(a, d)
    i === :begin && return n == 1 ? firstindex(a) : firstindex(a, d)
    i isa Expr && i.head !== :ref || return i
    return Expr(i.head, Any[_endpoints_of(x, a, d, n) for x in i.args]...)
end

# A branch arm's statements in order, its locals read before the
# definition's names; the last statement is the arm's value. A call that
# reads a local is not the same value in another definition, so calls here
# are not shared through `calls`.
function _eval_value_block(ex::Expr, lookup, label; calls, kernels)
    locals = Dict{Symbol,Any}()
    scoped(s::Symbol) = haskey(locals, s) ? locals[s] : lookup(s)
    any(st -> Meta.isexpr(st, :(=)), ex.args) && (calls = nothing)
    value = nothing
    for st in ex.args
        st isa LineNumberNode && continue
        if Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol
            value = locals[st.args[1]] =
                _eval_value_expr(st.args[2], scoped, label; calls, kernels)
        else
            value = _eval_value_expr(st, scoped, label; calls, kernels)
        end
    end
    return value
end

# `A{B}` is `Core.apply_type(A, B)`; a bound `A{<:B}` is the `UnionAll` Julia
# lowers it to.
function _eval_type_application(ex::Expr, ev)
    vars = TypeVar[]
    params = map(ex.args[2:end]) do p
        Meta.isexpr(p, (:<:, :>:), 1) || return ev(p)
        b = ev(p.args[1])
        v = p.head === :<: ? TypeVar(:T, Union{}, b) : TypeVar(:T, b, Any)
        push!(vars, v)
        return v
    end
    return foldr(UnionAll, vars; init = Core.apply_type(ev(ex.args[1]), params...))
end

function _eval_callee(fn, label)
    fn isa GlobalRef && return getglobal(fn.mod, fn.name)
    # A kernel the expression holds itself: a boundary of a kernel function
    # that the structure read-out states a data value by (`_sr_kernel_data`).
    fn isa ReactiveKernels.KernelSpec && return fn
    fn isa Symbol || throw(ContractValidationError(
        "[bind] $label: unsupported call head $(repr(fn))"))
    s = string(fn)
    if startswith(s, ".") && length(s) > 1 && fn !== :.
        op = Symbol(s[2:end])
        isdefined(PPLGeneratedModels, op) || throw(ContractValidationError(
            "[bind] $label: unknown operator $fn"))
        g = getglobal(PPLGeneratedModels, op)
        return (args...) -> broadcast(g, args...)
    end
    # The generated scope binds `logistic` to the distribution kernel; the
    # value vocabulary's `logistic` is the inverse-logit math function.
    fn === :logistic && return PPLGeneratedModels._ppl_logistic
    isdefined(PPLGeneratedModels, fn) || throw(ContractValidationError(
        "[bind] $label: unknown function $fn"))
    return getglobal(PPLGeneratedModels, fn)
end

function _materialize_derived_responses!(plan::StructuralPlan,
        columns::Dict{Symbol,ColumnData})
    derived = _derived_response_names(plan)
    isempty(derived) && return columns
    det_exprs = Dict{Symbol,Any}(a.name => a.expr for a in plan.assignments)
    for d in plan.derived
        det_exprs[d.name] = d.expr
    end
    for name in derived
        # Absent (`_absent_derived_responses!`): no value to evaluate.
        get(columns, name, nothing) isa _Absent && continue
        haskey(columns, name) && throw(ContractValidationError(
            "[bind] column $name is derived in the model — drop it from " *
            "bind_data (derived responses materialize from bound data)"))
        try
            # Frozen definitions supply their values here too, including
            # the response itself or a definition it reads. Its raw inputs
            # may be omitted, so do not evaluate those definitions again.
            value = _eval_derived_name(plan, name, det_exprs, columns,
                Dict{Symbol,Any}(pairs(plan.frozen.values)), name)
            # A gather from a partly-missing array retains its union
            # eltype even when every selected observation is present.
            # Narrow that representation without dropping any value;
            # selected missing values still fail response validation.
            if value isa AbstractArray && Missing <: eltype(value) &&
                    Base.nonmissingtype(eltype(value)) <: Real &&
                    !any(ismissing, value)
                value = Base.nonmissingtype(eltype(value)).(value)
            end
            value isa Number || value isa AbstractArray ||
                throw(ContractValidationError("[bind] derived response " *
                    "$name evaluated to $(summary(value)); a response " *
                    "observes a number or an array"))
            columns[name] = value
        catch e
            e isa ContractValidationError && rethrow()
            throw(ContractValidationError(
                "[bind] derived response $name failed to evaluate: " *
                sprint(showerror, e)))
        end
    end
    return columns
end

# Host evaluator for derived-response expressions: bound columns and
# (transitive) deterministic definitions resolve; sampled, latent,
# coefficient, and unknown names fail naming the response. Forms mirror
# the contract walkers (`_collect_vector_refs!` /
# `_collect_assignment_refs!`), which prove them before bind — anything
# else fails closed here too.
const _DERIVED_DOTTED_OPS = Dict{Symbol,Function}(
    :.+ => +, :.- => -, :.* => *, :./ => /, :.^ => ^, :.% => %,
    :.== => ==, :.!= => !=, :.< => <, :.> => >, :.<= => <=, :.>= => >=)
const _DERIVED_MATH_FNS = Dict{Symbol,Function}(
    :log => log, :log10 => log10, :log1p => log1p, :exp => exp,
    :expm1 => expm1, :sqrt => sqrt, :abs => abs)
const _DERIVED_SCALAR_FNS = Dict{Symbol,Function}(
    :+ => +, :- => -, :* => *, :/ => /, :^ => ^,
    :log => log, :log10 => log10, :log1p => log1p, :exp => exp,
    :expm1 => expm1, :sqrt => sqrt, :abs => abs, :tanh => tanh,
    :sum => sum, :mean => mean, :std => std, :var => var,
    :minimum => minimum, :maximum => maximum, :length => length)

function _eval_derived_name(plan::StructuralPlan, name::Symbol, det_exprs,
        columns, memo::Dict{Symbol,Any}, root::Symbol)
    haskey(memo, name) && return memo[name]
    haskey(columns, name) && return columns[name]
    haskey(det_exprs, name) || throw(ContractValidationError(
        "[bind] derived response $root reads $name which is not bound " *
        "data (responses derive from bound columns only)"))
    memo[name] = _eval_derived_node(
        det_exprs[name], plan, det_exprs, columns, memo, root)
    return memo[name]
end

function _eval_derived_node(ex, plan::StructuralPlan, det_exprs, columns,
        memo::Dict{Symbol,Any}, root::Symbol)
    ex isa Number && return ex
    ex isa GlobalRef && return getglobal(ex.mod, ex.name)
    ex isa Symbol &&
        return _eval_derived_name(plan, ex, det_exprs, columns, memo, root)
    ex isa Expr || throw(ContractValidationError(
        "[bind] derived response $root: unsupported literal $(repr(ex)) " *
        "(numeric literals only)"))
    if _contains_module_call(ex)
        # Functions as values: a module call (anywhere below) evaluates as
        # plain Julia over the resolved inputs.
        return _eval_value_expr(ex, nm -> _eval_derived_name(plan, nm,
            det_exprs, columns, memo, root), root)
    end
    if ex.head === :ref
        vals = Any[_eval_derived_node(a, plan, det_exprs, columns, memo, root)
            for a in ex.args]
        return getindex(vals...)
    end
    if ex.head === :call
        fn = ex.args[1]
        if fn isa Symbol && haskey(_DERIVED_DOTTED_OPS, fn)
            f = _DERIVED_DOTTED_OPS[fn]
            vals = Any[_eval_derived_node(a, plan, det_exprs, columns, memo, root)
                for a in ex.args[2:end]]
            return broadcast(f, vals...)
        end
        if fn isa Symbol && haskey(_DERIVED_SCALAR_FNS, fn)
            f = _DERIVED_SCALAR_FNS[fn]
            vals = Any[_eval_derived_node(a, plan, det_exprs, columns, memo, root)
                for a in ex.args[2:end]]
            return f(vals...)
        end
        return throw(ContractValidationError(
            "[bind] derived response $root: `$fn` is not admitted in a " *
            "derived response (elementwise operators, elementwise math, " *
            "`ifelse`, and scalar/reduction calls only)"))
    end
    if ex.head === :.
        # `f.(x)` / `ifelse.(c, x, y)` — the contract walker proves the
        # `f.(tuple)` shape before bind.
        f = ex.args[1]
        args = ex.args[2].args
        if f === :ifelse
            vals = Any[_eval_derived_node(a, plan, det_exprs, columns, memo, root)
                for a in args]
            return ifelse.(vals...)
        end
        f isa Symbol && haskey(_DERIVED_MATH_FNS, f) && length(args) == 1 ||
            throw(ContractValidationError(
                "[bind] derived response $root: `$(repr(ex))` is not " *
                "admitted in a derived response (single-argument " *
                "elementwise math only)"))
        return _DERIVED_MATH_FNS[f::Symbol].(
            _eval_derived_node(args[1], plan, det_exprs, columns, memo, root))
    end
    return throw(ContractValidationError(
        "[bind] derived response $root: unsupported expression head " *
        "$(ex.head) in a derived response"))
end

"""
    bind_data(plan, columns; roles=Dict(), dims=Dict(), conditioned=plan.conditioned,
              frozen=plan.frozen, response_cell_ranks=…) -> StructuralPlan

`columns` accepts a symbol-keyed `AbstractDict` or a `NamedTuple` of data
values, as does value-based `lower_rkppl`. Named tuples use the same binding
and validation path as dictionaries; neither container nor its values is mutated.
Attach `columns` to a structure-only plan (or rebind an already-bound one,
replacing columns + roles): infer column roles, merge explicit `roles` over
them, and run data validation. Returns a NEW bound plan; the input is
untouched. Inference precedence: response > trials > evidence > weight >
group > predictor > data; term columns are the only `:predictor` source, so
assignment/extra columns stay `:data`; `:group` is an explicit role. The retired `dims`
argument accepts only an empty dictionary; array dimensions and plate ranges
come from authored expressions. Data values are numbers or arrays of any shape; observation
values follow their authored broadcast axes and structured operations retain
their own shape requirements. Data-only module definitions needed by structural
consumers are evaluated here, once, and bound under their own names — never
supplied by the caller. Whole-value definitions used only by scalar factors
or parameter-dependent module calls remain in the graph for RK preparation
to freeze, independently of conditioning. A model-level definition may be a
number or an array of any shape and carries no `n_obs` requirement. So does a model-level
data input: a column every definition reads only inside an argument of an
undotted module call (`gx_m = f(gx)`, or inlined `(b .* f(gx))[g]`) and no
response, predictor or other slot names — it may have any length or shape
and never sets `n_obs` (see `_model_level_inputs`).

`frozen` ([`FrozenValues`](@ref), as [`frozen_values`](@ref) reads it from
another binding) supplies data-only definitions by value: each takes its
frozen value exactly where binding would have evaluated it, whether binding
binds it as data or RK preparation folds it (a whole value a
parameter-dependent call reads, supplied to preparation as a HAVE value).
A data input that only frozen definitions read may be left out: binding binds
it absent with the type and size `frozen` records, so the program is the one
a binding with that input generates, and nothing reads it. Supplying a frozen
definition as data is refused, as for any definition. A rebinding keeps its
plan's frozen values unless `frozen` replaces them; `frozen = nothing`
evaluates every definition again.

A dotted plate likelihood such as `y[i] .~ Normal.(mu[i], s)`, or a
caller-owned law's `y[i] .~ LogDensity.(f, mu[i], s)`, can infer
array cells on the first binding from the law arguments its cell reads per
index: a collected location or scale, a cell local included. If their result
types are opaque, pass `response_cell_ranks=(y=1,)` for vectors or `(y=2,)`
for matrices; a predictive query whose laws then hold arrays per index says
so. The law arguments supply each cell's dimensions at prediction.
Rebinding inherits the declarations unless a new named tuple or dictionary
replaces them. Observed cells must agree with their declared rank.

Binding resolves module values and calls in a package-owned latest-world
scope, including definitions just evaluated in a builder.
"""
bind_data(plan::StructuralPlan, columns::NamedTuple; kwargs...) =
    bind_data(plan, Dict{Symbol,Any}(pairs(columns)); kwargs...)

function bind_data(plan::StructuralPlan, columns::AbstractDict{Symbol};
        roles::Dict{Symbol,Symbol} = Dict{Symbol,Symbol}(),
        dims::AbstractDict{Symbol,<:Integer} = Dict{Symbol,Int}(),
        conditioned = plan.conditioned, response_cell_ranks = _binding_cell_ranks(plan),
        frozen::Union{FrozenValues,Nothing} = plan.frozen)
    # Resolve the callee binding in the same scope as its evaluation: on
    # Julia 1.12, a call-only invokelatest cannot see a just-created binding
    # while evaluating its function argument in the caller's older world.
    return _with_structural_cache() do
        _with_bind_memo() do
            Base.invokelatest(_bind_data_latest, plan, columns; roles, dims, conditioned,
                response_cell_ranks, frozen = something(frozen, FrozenValues()))
        end
    end
end

Base.@nospecializeinfer function _bind_data_latest(input_plan::StructuralPlan,
        @nospecialize(columns::AbstractDict{Symbol});
        roles::Dict{Symbol,Symbol} = Dict{Symbol,Symbol}(),
        dims::AbstractDict{Symbol,<:Integer} = Dict{Symbol,Int}(),
        conditioned = input_plan.conditioned, response_cell_ranks = _binding_cell_ranks(input_plan),
        frozen::FrozenValues = input_plan.frozen)
    # `plan` is reassigned below and captured by closures, so Julia boxes it;
    # declared, its uses stay typed (snag downstream-workl-75f8cba4).
    plan::StructuralPlan = input_plan
    sampled = _structural_set(plan, (:sampled_names,); columns = :none, fresh = false) do
        Set{Symbol}(p.name for ps in (plan.parameters, plan.factors, plan.array_parameters,
            plan.vector_parameters, plan.plate_parameters) for p in ps)
    end
    observing = intersect(sampled, Set{Symbol}(_conditioned_names(conditioned)))
    conditioned = union(plan.conditioned, observing)
    plan = _with(plan; conditioned = _interned(plan,
        (:conditioned, _names_id(plan, conditioned)), conditioned))
    # Binding never mutates its input's columns: the verdict holds for the
    # structure, whatever data it binds next.
    _structural(plan, (:validate_structure,); columns = :identity, n_obs = true) do
        validate_structure(plan)
        true
    end
    isempty(dims) || _fail(:bind, "dims keys are not consumed: use explicit array dimensions and authored @plate ranges")
    isempty(columns) && _has_observation_axis(plan) && throw(ContractValidationError(
        "[bind] bind_data requires non-empty columns"))
    columns = _checked_columns(columns)
    # Rebinding a binding: what it left absent stays absent unless supplied.
    filter!(p -> _supplied(last(p)), columns)
    frozen_inputs = _bind_frozen!(plan, columns, frozen)
    # Every step below sizes and evaluates with this binding's record, which
    # `frozen` may supply in place of the plan's own (`bind_data(fit, …; frozen)`).
    ranks = _response_cell_ranks(plan, response_cell_ranks)
    plan = _with(plan; frozen, data_values = _BindingData(ranks))
    merge!(plan.data_values.values, pairs(frozen.values))
    _absent_observations!(plan, columns)
    _route_conditioned_values!(plan, columns)
    _route_bound_values!(plan, columns)
    _check_number_arguments(plan, columns)
    _absent_derived_responses!(plan, columns, frozen)
    _scalar_responses_as_observations!(plan, columns)
    plan = _split_data_definitions(plan, Set{Symbol}(keys(columns)))
    # Value matrices bind next, as data: every later step reads them
    # exactly like a caller-supplied matrix.
    _materialize_value_matrices!(plan, columns)
    raw = Set{Symbol}(keys(columns))
    computed = _materialize_module_data!(plan, columns; frozen = frozen.values)
    _size_absent_responses!(plan, columns)
    # Raw inputs read only as whole values (module-call arguments,
    # gathered values): no n_obs anchor.
    inputs, _ = _model_level_inputs(plan, raw)
    union!(inputs, (_conditioned_input(n) for n in _conditioned_inputs(plan)))
    _materialize_derived_responses!(plan, columns)
    _check_response_cell_ranks(ranks, columns)
    # A derived response that evaluates to a number is one observation,
    # exactly like the same number bound as data.
    _scalar_responses_as_observations!(plan, columns)
    _prepare_missing_responses!(plan, columns)
    for (k, v) in roles
        haskey(columns, k) || throw(ContractValidationError(
            "[bind] role for unknown column $k"))
        v in COLUMN_ROLES || throw(ContractValidationError(
            "[bind] unknown role $v for column $k (choose from $COLUMN_ROLES)"))
    end
    inferred = Dict{Symbol,Symbol}(k => :data for k in keys(columns))
    for pred in plan.predictors, t in pred.terms, c in t.columns
        haskey(inferred, c) && _upgrade_role!(inferred, c, :predictor)
    end
    for r in plan.responses
        r.weights !== nothing && haskey(inferred, r.weights) &&
            _upgrade_role!(inferred, r.weights, :weight)
        r.trials isa Symbol && haskey(inferred, r.trials) &&
            _upgrade_role!(inferred, r.trials, :trials)
        for b in (r.evidence.lower, r.evidence.upper)
            b isa Symbol && haskey(inferred, b) &&
                _upgrade_role!(inferred, b, :evidence)
        end
    end
    for r in plan.responses
        haskey(inferred, r.response) && (inferred[r.response] = :response)
        for c in r.count_columns
            haskey(inferred, c) && (inferred[c] = :response)
        end
        for c in r.extra_responses
            haskey(inferred, c) && (inferred[c] = :response)
        end
        for c in r.threshold_columns
            haskey(inferred, c) && _upgrade_role!(inferred, c, :predictor)
        end
    end
    merged = merge(inferred, roles)
    merged = _interned(plan, (:roles, _roles_id(plan, merged)), merged)
    # Observation statements determine their own axes; unrelated axes add
    # their likelihood rows without sizing one value from another's extent.
    axis_plan = _with(plan; columns = columns)
    n = if !_has_observation_axis(axis_plan)
        1
    else
        axes = _observation_axes(axis_plan)
        axes === nothing ? _bind_nrows(columns,
            (_mi_managed_columns(plan), computed, inputs, frozen_inputs)) : axes.total
    end
    # Latent plates over values now know their cell counts; the data-only
    # indices selecting their prior inputs evaluate like any other.
    isempty(_bind_plate_extents!(_with(axis_plan; n_obs = n), columns)) ||
        _materialize_module_data!(plan, columns; already = computed,
            frozen = frozen.values)
    _bind_response_range_indices!(plan, columns)
    maps = _eval_levelmaps(plan.levelmaps, columns)
    map_key = map(m -> (m.predictor, m.column, _sequence_id(plan, :level_values, m.values),
        m.source, m.subset), maps)
    maps = _interned(plan, :levelmaps, map_key, maps)
    responses2, vectors2 =
        _infer_leveled_sizes(plan.responses, plan.vector_parameters, columns,
            plan.predictors, _with(plan; columns = columns, n_obs = n))
    responses2 = _interned(plan, :responses, responses2)
    vectors2 = _interned(plan, :vector_parameters, vectors2)
    bound = _with(plan; responses = responses2, columns = columns,
        n_obs = n, roles = merged, levelmaps = maps,
        vector_parameters = vectors2, frozen = frozen)
    _size_absent_conditioned_arrays!(bound)
    _validate_conditioned_values(bound)
    validate_data(bound)
    _validate_cell_gathers(bound)
    return bound
end

# A response may be absent when replaying a fit. Bind its plate extent
# once so the parameter unpacker can still read the size at run time.
function _plate_observation_extent(plan, p)
    range = p.range
    observed(name) = name in plan.conditioned ||
        any(r -> r.response === name, plan.responses)
    _plate_count_range(range) && return _reads_through_definitions(observed, plan, range)
    source = range isa Symbol ? range :
        Meta.isexpr(range, :call) && _symbol_in(range.args[1], (:eachindex, :axes)) ?
            range.args[2] : nothing
    return source isa Symbol && observed(source)
end

# Does `ex` read a name that satisfies `found`, directly or through the
# definitions it names (`1:N` with `N = length(y)` reads `y`)?
function _reads_through_definitions(found, plan::StructuralPlan, ex)
    exprs = Dict{Symbol,Any}(d.name => d.expr for d in _definitions(plan))
    seen = Set{Symbol}()
    pending = collect(_expr_value_symbols(ex))
    while !isempty(pending)
        name = pop!(pending)
        name in seen && continue
        push!(seen, name)
        found(name) && return true
        haskey(exprs, name) && append!(pending, _expr_value_symbols(exprs[name]))
    end
    return false
end

# Supply the size used by the packed coordinates and by per-cell prior inputs.
function _bind_plate_extents!(plan::StructuralPlan, columns)
    reads = _definition_value_reads(plan)
    inputs = Set{Symbol}()
    for p in plan.plate_parameters
        input = _plate_extent_input(p.name)
        (input in reads || _plate_observation_extent(plan, p)) || continue
        haskey(columns, input) && _fail(p.label, "internal input $input " *
            "is the latent's cell count — drop it from bind_data")
        columns[input] = _plate_rows(plan, p)
        push!(inputs, input)
    end
    # Retained plate columns over a value (`@plate for i in eachindex(la)`
    # with `la` computed): bound data that establish the value's shape also
    # establish the cell indices, so the plate's index lane is data and RK
    # caches the cells' data-only work at preparation.
    extents = Set{Symbol}()
    for (name, it) in _value_plate_iterators(plan)
        _symbol_haskey(columns, it.args[2]) && continue
        input = _value_extent_input(it)
        input in extents && continue
        haskey(columns, input) && _fail(name, "internal input $input " *
            "is the plate's cell count — drop it from bind_data")
        n = _value_iterator_length(plan, name, _authored_spelling(it); required = false)
        n === nothing && continue
        columns[input] = n
        push!(extents, input)
    end
    return inputs
end

# The names every definition reads, once per structure (shared).
_definition_value_reads(plan::StructuralPlan) =
    _structural(plan, (:definition_value_reads,); columns = :none, fresh = false) do
        reads = Set{Symbol}()
        for d in _definitions(plan)
            _expr_value_symbols(d.expr, reads)
        end
        reads
    end

# `name => iterator` of every definition that is an authored retained plate
# column over a value, once per structure (shared).
_value_plate_iterators(plan::StructuralPlan) =
    _structural(plan, (:value_plate_iterators,); columns = :none, fresh = false) do
        out = Pair{Symbol,Expr}[]
        for d in _definitions(plan)
            it = _value_plate_iterator(d.name, d.expr)
            it === nothing || push!(out, d.name => it)
        end
        out
    end

# The value iterator (`Base.eachindex(v)` / `Base.axes(v, d)`) of an
# authored retained plate column (`_desugar_selected_plate`), or `nothing`.
function _value_plate_iterator(name::Symbol, ex; include_generated::Bool = false)
    Base.isgensym(name) && !include_generated && return nothing
    it = _selected_plate_indices(ex)
    Meta.isexpr(it, :call) && it.args[2] isa Symbol || return nothing
    it.args[1] == GlobalRef(Base, :eachindex) && length(it.args) == 2 && return it
    it.args[1] == GlobalRef(Base, :axes) && length(it.args) == 3 &&
        it.args[3] isa Int && return it
    return nothing
end

_value_extent_input(it::Expr) = length(it.args) == 2 ?
    Symbol("_rkppl_extent_", it.args[2]) :
    Symbol("_rkppl_extent_", it.args[2], "_", it.args[3])

function _route_conditioned_values!(plan, columns)
    for name in _conditioned_inputs(plan)
        input = _conditioned_input(name)
        if haskey(columns, name)
            columns[input] = pop!(columns, name)
        end
        haskey(columns, input) || _fail(:condition, "missing observed value $name")
        # A conditioned declaration (`y ~ MvNormal(m, S)`, `y ~ LogDensity(f, …)`,
        # `y[1:n] .~ D`) observes its declared value whole: there are no
        # presence lanes to skip a missing entry, and evaluating its law at
        # `missing` defines no density.
        _holds_missing(columns[input]) && _fail(name, "observation $name holds missing " *
            "entries, but its declaration observes the whole value, so a missing entry " *
            "cannot be skipped on its own; observe the entries one by one with `.~` " *
            "under a law of one entry, or bind only complete values")
    end
    return columns
end

# `missing`, or an array holding it at any depth (`[[1, missing], [2]]`).
_holds_missing(x) = x === missing || x isa AbstractArray &&
    (Missing <: eltype(x) ? any(ismissing, x) : !(eltype(x) <: Number) && any(_holds_missing, x))

function _validate_conditioned_values(plan::StructuralPlan)
    # Definitions already have a graph value and are validated as factors;
    # they require no separate caller-supplied observed value.
    known = Set{Symbol}(p.name for p in plan.factors if p.name in plan.conditioned)
    for p in plan.parameters
        p.name in plan.conditioned || continue
        push!(known, p.name)
        p.family === :external && continue
        plan.columns[_conditioned_input(p.name)] isa Number ||
            _fail(:condition, "$(p.name) is scalar; broadcast an observation vector with `.~`")
        if p.family === :binomial
            if all(s -> _reads_data_only(plan, s, _all_name_set(plan), Set{Symbol}()),
                    _expr_value_symbols(p.args.arg1))
                n = _layout_bound(plan, p.args.arg1)
                n isa Real && isfinite(n) && isinteger(n) && n >= 0 || _fail(p.label,
                    "Binomial trials must be a nonnegative integer, got $(repr(n))")
            end
            probability = p.args.arg2
            if probability isa Number || _symbol_haskey(plan.columns, probability)
                value = probability isa Number ? probability : plan.columns[probability::Symbol]
                value isa Real && 0 <= value <= 1 || _fail(p.label,
                    "Binomial probability must be a scalar in [0,1], got $(repr(value))")
            end
        end
    end
    for p in plan.array_parameters
        p.name in plan.conditioned || continue
        push!(known, p.name)
        value = plan.columns[_conditioned_input(p.name)]
        value isa AbstractArray && size(value) == Tuple(_array_dims(plan, p)) ||
            _fail(:condition, "$(p.name) needs shape $(Tuple(_array_dims(plan, p)))")
    end
    for p in plan.vector_parameters
        p.name in plan.conditioned || continue
        push!(known, p.name)
        value = plan.columns[_conditioned_input(p.name)]
        value isa AbstractVector && length(value) == p.size ||
            _fail(:condition, "$(p.name) needs a vector of length $(p.size)")
    end
    for p in plan.plate_parameters
        p.name in plan.conditioned || continue
        push!(known, p.name)
        value = plan.columns[_conditioned_input(p.name)]
        n = _plate_rows(plan, p)
        value isa AbstractVector && length(value) == n ||
            _fail(:condition, "$(p.name) needs a vector of length $n")
    end
    isempty(setdiff(plan.conditioned, known)) || _fail(:condition,
        "conditioned names must have sampling declarations")
    return nothing
end

# Bind-time level inference (the LevelMap binder-evaluation precedent):
# `n_levels === nothing` fills structurally (CategoricalLogit: 1 +
# predictor count; Multinomial: count-column count), from the law's stated
# support (cutpoint count + 1; a Categorical's probability-vector width), or
# from the response column (max(y), every code observed); vector-param
# `size === nothing` fills from the linked response (K−1 thresholds, K
# simplex), or a declared value shape. Explicit values assert against the
# inference. Returns new (immutable) vectors; unbound plans keep
# `nothing`.
function _dirichlet_size(plan, alpha, label)
    alpha isa AbstractVector && return length(alpha)
    alpha isa Expr && alpha.head === :vect && return length(alpha.args)
    _is_fill_call(alpha) && return alpha.args[3]
    plan === nothing && _fail(label, "Dirichlet concentration shape requires a bound plan")
    if alpha isa Symbol
        if haskey(plan.columns, alpha)
            value = plan.columns[alpha]
            value isa AbstractVector || _fail(label, "Dirichlet concentration $alpha must be a vector")
            isempty(value) && _fail(label, "Dirichlet concentration vector $alpha must be nonempty")
            all(x -> x isa Real && isfinite(x) && x > 0, value) || _fail(label,
                "Dirichlet concentrations in $alpha must be finite and strictly positive")
            return length(value)
        end
        d = _find_definition(plan, alpha)
        d === nothing || return _dirichlet_size(plan, d.expr, label)
    end
    axes = _value_axes(plan, alpha; data_axes = true)
    if axes !== nothing && length(axes) == 1
        return _array_dim_size(plan, Symbol(label), label, only(axes))
    end
    # A data-only constructor such as `ones(K)` has a concrete value at
    # binding even when the symbolic array-shape walker cannot infer it.
    names = _all_name_set(plan)
    all(s -> _reads_data_only(plan, s, names, Set{Symbol}()),
        _expr_value_symbols(alpha)) || _fail(label,
        "Dirichlet concentration must have a known vector shape; got $(repr(alpha))")
    value = _bound_data_value(plan, alpha, label, "Dirichlet concentration")
    value isa AbstractVector || _fail(label,
        "Dirichlet concentration must be a vector; got $(summary(value))")
    isempty(value) && _fail(label, "Dirichlet concentration vector must be nonempty")
    all(x -> x isa Real && isfinite(x) && x > 0, value) || _fail(label,
        "Dirichlet concentrations must be finite and strictly positive")
    return length(value)
end

function _resolve_vector_extent(p::VectorParameter, plan, columns, responses)
    # A bound plan retains the authored expression for rebinding. Its
    # previous concrete size belongs to the previous data.
    extent = p.extent_expr === nothing ? p.size : p.extent_expr
    if extent === nothing && haskey(_VECTOR_ELEMENT_FAMILIES, p.family)
        reader = findfirst(r -> r.thresholds === p.name, responses)
        reader === nothing && return p
        name = responses[reader].response
        haskey(columns,name) || _fail(p.label,"vector $(p.name) length needs bound data $name")
        extent = length(DataAPI.levels(columns[name])) - 1
    elseif extent isa Union{Symbol,Expr}
        definitions = Dict(a.name => a.expr for a in
            (plan === nothing ? () : _definitions(plan)))
        active = Set{Symbol}()
        function lookup(name)
            _holds_bound_value(plan, columns, name) && return _bound_value(plan, columns, name)
            haskey(definitions,name) && name ∉ active || _fail(p.label,
                "vector $(p.name) length needs data-only value $name")
            push!(active,name)
            value = _memoized_data(plan, name) do
                _eval_value_expr(resolve_levels(definitions[name]),lookup,p.label)
            end
            delete!(active,name)
            return value
        end
        resolve_levels(ex) = ex isa Expr ? Expr(ex.head,
            (i == 1 && ex.head === :call && a === :levels ? GlobalRef(DataAPI,:levels) :
                resolve_levels(a) for (i,a) in enumerate(ex.args))...) : ex
        extent = try
            _eval_value_expr(resolve_levels(extent),lookup,p.label)
        catch e
            e isa ContractValidationError && rethrow()
            _fail(p.label,"vector $(p.name) length failed in Julia: " * sprint(showerror,e))
        end
    else
        return p
    end
    extent isa Integer && !(extent isa Bool) && extent >= 0 || _fail(p.label,
        "vector $(p.name) length must be a nonnegative integer, got $(repr(extent))")
    return _with(p;size=Int(extent))
end

function _data_threshold_extent(::Symbol, cuts, label)
    cuts isa AbstractVector && all(x -> x isa Real, cuts) || _fail(label,
        "thresholds must be a real vector; got $(summary(cuts))")
    return length(cuts)
end
function _data_threshold_extent(::ThresholdRows, cuts, label)
    cuts isa AbstractArray || _fail(label,
        "broadcast thresholds must contain one real vector per observation")
    # Empty observation domains need no threshold read. Ragged vectors may
    # define different supports; the response validator checks each lane.
    return maximum(c -> _data_threshold_extent(:shared, c, label), cuts; init = 0)
end

function _infer_leveled_sizes(responses::Vector{LikelihoodSpec},
        vectors::Vector{VectorParameter}, columns::AbstractDict{Symbol},
        predictors::Vector{PredictorSpec} = PredictorSpec[],
        plan = nothing)
    # Explicit extents are ordinary data-only Julia expressions. Resolve
    # them before responses read the vector's declared support.
    vectors = VectorParameter[_resolve_vector_extent(p, plan, columns, responses) for p in vectors]
    out_r = LikelihoodSpec[]
    for r in responses
        _is_leveled_family(r.family) || (push!(out_r, r); continue)
        # Logit slices carry K in their own length; nothing to infer.
        _categorical_logit_slices(r) && (push!(out_r, r); continue)
        # A stated threshold vector owns its extent, including categories
        # absent from these observations. An inferred extent still comes
        # from contiguous observed level codes.
        tp = r.thresholds === nothing ? nothing :
            findfirst(p -> p.name === r.thresholds, vectors)
        declared = _is_ordered_family(r.family) && tp !== nothing ?
            vectors[tp].size : nothing
        if plan !== nothing && _computed_thresholds(plan, r)
            # No value to read at binding: the program reads the computed
            # vector's length. Record the largest observed level, which
            # sizes nothing; every code is checked against the length then.
            push!(out_r, _with(r; n_levels = _largest_observed_level(plan, r)))
            continue
        end
        if _is_ordered_family(r.family) && tp === nothing && r.thresholds !== nothing
            cuts = _bound_data_value(plan, _threshold_name(r.thresholds), r.label, "thresholds")
            if r.thresholds isa ThresholdRows
                cuts = _response_slot_column(plan, r, r.thresholds.name,
                    "threshold vectors"; value = cuts)
            end
            kind = _group_thresholds(plan, r) ? ThresholdRows(r.thresholds) : r.thresholds
            declared = _data_threshold_extent(kind, cuts, r.label)
        end
        K = declared !== nothing ? declared + 1 : if r.n_levels === nothing &&
                (r.family === CategoricalFam ||
                    (r.evidence.kind !== :none && r.family !== CategoricalLogitFam))
            # A categorical's probability vector states its support, as
            # cutpoints do: categories absent from these observations keep
            # their entries. Clamp endpoints need not be category integers
            # either. Infer the law's support from its explicit
            # probability/threshold vector first.
            ref = r.family === CategoricalFam ? r.predictor : r.thresholds
            vi = findfirst(v -> v.name === ref, vectors)
            width = if vi !== nothing
                v = vectors[vi]
                v.family === :simplex_dirichlet ? _dirichlet_size(plan, v.args.arg1, v.label) : v.size
            elseif haskey(columns, ref) && columns[ref] isa AbstractVector{<:Real}
                # One shared probability/threshold vector; per-row vectors
                # carry no single width here.
                length(columns[ref])
            else
                nothing
            end
            width === nothing ? _infer_response_levels(r, columns) :
                width + (r.family === CategoricalFam ? 0 : 1)
        else
            _infer_response_levels(r, columns)
        end
        # Data cutpoints define their support on every bind. A level count
        # inferred by an earlier bind is not a model declaration.
        fixed_thresholds = _is_ordered_family(r.family) && tp === nothing && r.thresholds !== nothing
        push!(out_r, fixed_thresholds ? _with(r; n_levels = K) : _with_levels(r, K))
    end
    by_label = Dict{Symbol,LikelihoodSpec}(r.label => r for r in out_r)
    thresh_link = Dict{Symbol,Symbol}()
    simplex_link = Dict{Symbol,Symbol}()
    coefs_link = Dict{Symbol,Symbol}()
    mixture_link = Dict{Symbol,Symbol}()
    for r in out_r
        r.thresholds isa Symbol && (thresh_link[r.thresholds] = r.label)
        r.threshold_coefs !== nothing && (coefs_link[r.threshold_coefs] = r.label)
        if _is_simplex_family(r.family)
            simplex_link[r.predictor] = r.label
        end
        if r.family === MixtureFam && r.mixture_weights isa Symbol
            mixture_link[r.mixture_weights] = r.label
        end
    end
    out_v = VectorParameter[]
    for p in vectors
        if p.family === :simplex_dirichlet && p.size === nothing && p.extent_expr === nothing &&
                (plan === nothing || all(s -> _reads_data_only(plan, s,
                    _all_name_set(plan), Set{Symbol}()),
                    _expr_value_symbols(p.args.arg1)))
            # Preserve inferred concentration sizing just like an authored
            # data expression, without changing the linked-width checks.
            # A live concentration (`Dirichlet(3, a)`, `a .+ 0.5`) is not
            # data; its structural length comes from `_dirichlet_size`.
            p = _with(p; extent_expr = Expr(:call, :length, p.args.arg1))
        end
        concentration_size = p.family === :simplex_dirichlet ?
            _dirichlet_size(plan, p.args.arg1, p.label) : nothing
        if haskey(thresh_link, p.name)
            K = by_label[thresh_link[p.name]].n_levels
            K === nothing && _fail(p.label, "internal: linked n_levels unresolved")
            want = K - 1
            p.size === nothing || p.size == want || _fail(p.label,
                "thresholds size $(p.size) disagrees with n_levels $K " *
                "(thresholds number K−1)")
            push!(out_v, _with(p; size = want))
        elseif haskey(coefs_link, p.name)
            lr = by_label[coefs_link[p.name]]
            K = lr.n_levels
            K === nothing && _fail(p.label, "internal: linked n_levels unresolved")
            want = (K - 1) * length(lr.threshold_columns)
            p.size === nothing || p.size == want || _fail(p.label,
                "threshold_coefs size $(p.size) disagrees with n_levels $K " *
                "× $(length(lr.threshold_columns)) columns (packs (K−1)×p = $want)")
            push!(out_v, _with(p; size = want))
        elseif haskey(simplex_link, p.name)
            K = by_label[simplex_link[p.name]].n_levels
            K === nothing && _fail(p.label, "internal: linked n_levels unresolved")
            p.size === nothing || p.size == K || _fail(p.label,
                "simplex size $(p.size) disagrees with n_levels $K")
            concentration_size == K || _fail(p.label,
                "Dirichlet concentration length $(concentration_size) " *
                "disagrees with n_levels $K")
            push!(out_v, _with(p; size = K))
        elseif haskey(mixture_link, p.name)
            K = _mixture_component_count(by_label[mixture_link[p.name]])
            K >= 1 || _fail(p.label, "internal: linked mixture unresolved")
            p.size === nothing || p.size == K || _fail(p.label,
                "mixture weights size $(p.size) disagrees with the " *
                "$K components")
            concentration_size == K || _fail(p.label,
                "Dirichlet concentration length $(concentration_size) " *
                "disagrees with the $K mixture components")
            push!(out_v, _with(p; size = K))
        elseif p.family in _JOINT_FACTOR_FAMILIES
            # Joint-factor sizes are structural (concrete at construction,
            # validated against the joint width) — bind passes them through.
            p.size === nothing && _fail(p.label,
                "internal: joint-factor size unresolved at bind")
            push!(out_v, p)
        elseif haskey(_VECTOR_ELEMENT_FAMILIES, p.family) && p.size !== nothing
            # A plain vector with a concrete structural size (read whole
            # by definitions or unused) retains its declared extent.
            push!(out_v, p)
        elseif _is_ordered_parameter(p.family) && p.size !== nothing
            # A free-standing ordered vector (`c ~ Ordered(Normal(0, 1), 3)`
            # read as a value) has its literal structural size.
            push!(out_v, p)
        elseif p.family === :simplex_dirichlet
            # A free-standing simplex (functions as values: definitions
            # compute with it, `cumsum(vcat(0.0, zeta))`) sizes from its
            # literal concentration.
            want = concentration_size
            p.size === nothing || p.size == want || _fail(p.label,
                "simplex size $(p.size) disagrees with its concentration " *
                "length $want")
            push!(out_v, _with(p; size = want))
        else
            _fail(p.label, "vector parameter $(p.name) needs a declared extent " *
                "or a linked response from which to infer it")
        end
    end
    return out_r, out_v
end

# The largest level code a response observes (1 when it observes none),
# read through one array per index. It records the observations' extent for
# a response whose computed thresholds give the law's support at run time.
function _largest_observed_level(plan, r::LikelihoodSpec)
    col = get(plan.columns, r.response, nothing)
    col isa AbstractArray && _supplied(col) || return 1
    codes = _holds_arrays(col) ? Iterators.flatten(col) : col
    return maximum(x -> x isa Integer ? Int(x) : 1, codes; init = 1)
end

function _infer_response_levels(r::LikelihoodSpec, columns::AbstractDict{Symbol})
    if r.family === CategoricalLogitFam
        return 2 + length(r.extra_predictors)
    elseif r.family === MultinomialFam
        return 1 + length(r.count_columns)
    end
    r.n_levels !== nothing && return r.n_levels
    haskey(columns, r.response) ||
        _fail(r.label, "response column $(r.response) missing")
    col = _vector_column(columns, r.response, r.label, "response")
    (eltype(col) <: Integer && eltype(col) !== Bool && !isempty(col)) ||
        _fail(r.label, "a leveled response must hold integers 1..K")
    K = maximum(col)
    K >= 1 || _fail(r.label, "a leveled response must hold integers 1..K")
    sort(unique(col)) == collect(1:K) || _fail(r.label,
        "an inferred leveled response must cover every level 1..$K " *
        "(declare ordinal cutpoints to state unobserved categories)")
    return K
end

# Rebuild a response with concrete n_levels (explicit values already
# asserted structurally; inference fills `nothing`).
function _with_levels(r::LikelihoodSpec, K::Int)
    r.n_levels === nothing || r.n_levels == K || _fail(r.label,
        "n_levels $(r.n_levels) disagrees with the bound data " *
        "(inferred K = $K)")
    return _with(r; n_levels = K)
end

# Field-preserving copy: rebuild `x` through its all-fields positional
# constructor, replacing only the named fields. A hand-written field list
# silently resets every field added after it was written; unknown override
# names fail loudly.
_with(x; overrides...) = _with_fields(x, values(overrides))

@generated function _with_fields(x::T, overrides::NamedTuple{K}) where {T,K}
    names = fieldnames(T)
    for k in K
        k in names || return :(throw(ArgumentError($("$T has no field $k"))))
    end
    args = (k in K ? :(getfield(overrides, $(QuoteNode(k)))) :
        :(getfield(x, $(QuoteNode(k)))) for k in names)
    return :($T($(args...)))
end
