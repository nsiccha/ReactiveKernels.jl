# Vector-valued constructor arguments retain their Julia broadcast boundary.
# Reuse the whole-event density path for observed built-in laws, independently
# of whether their arguments are data, definitions, or sampled values.

# Expression-only normalization for a constructor known to return one law.
# Cells and scans can use it for latent as well as observed statements: it
# never rewrites to LogDensity or changes `~` into `.~`. An outer Ref shares
# a law only in a broadcasting statement; a Ref operand shares its value
# inside a dotted constructor in either statement role.
function _shared_vector_constructor(rhs; broadcast::Bool=false)
    heads = (:Categorical, :MvNormal, :MvNormalCholesky, :Dirichlet)
    if broadcast && _is_ref_call(rhs)
        inner = _shared_vector_constructor(rhs.args[2])
        Meta.isexpr(inner, :call) && !isempty(inner.args) &&
            _symbol_in(inner.args[1], heads) && return inner
        return rhs
    end
    _is_dotted_call(rhs) && _symbol_in(rhs.args[1], heads) || return rhs
    args = rhs.args[2].args
    all(a -> a isa Number || _is_ref_call(a), args) || return rhs
    return Expr(:call, rhs.args[1],
        (a isa Number ? a : a.args[2] for a in args)...)
end

function _vector_observation_rhs(rhs; broadcast::Bool, simplex_parameters=Set{Symbol}(),
        count_columns::Bool=false)
    rhs = _shared_vector_constructor(rhs; broadcast)
    if _is_ref_call(rhs)
        # Ref shares the resulting law, not each of its constructor inputs.
        # Only a plain constructor is necessarily one law here.
        (!broadcast || _is_dotted_call(rhs.args[2])) && return nothing
        return _vector_observation_rhs(rhs.args[2]; broadcast, simplex_parameters,
            count_columns)
    end
    dotted = _is_dotted_call(rhs)
    (dotted || Meta.isexpr(rhs, :call)) && !isempty(rhs.args) || return nothing
    head = rhs.args[1]
    _symbol_in(head, (:Categorical, :MvNormal, :MvNormalCholesky, :Multinomial)) ||
        return nothing
    args = dotted ? rhs.args[2].args : rhs.args[2:end]
    law = GlobalRef(@__MODULE__, :LogDensity)
    head === :Multinomial && return _multinomial_observation_rhs(law, args;
        dotted, broadcast, simplex_parameters, count_columns)
    if _symbol_in(head, (:MvNormal, :MvNormalCholesky)) && !dotted
        constructor = head === :MvNormal ? :_ppl_mvnormal_observation :
            :_ppl_mvnormal_cholesky_observation
        # This constructor is a shared argument to the outer density, so it
        # runs before the observation plate, including an empty plate.
        constructed = Expr(:call, GlobalRef(@__MODULE__, constructor), args...)
        return Expr(:call, law, GlobalRef(@__MODULE__, :_ppl_preconstructed_logdensity), constructed)
    end
    if head === :Categorical && !dotted
        # Construct and check a shared law before iterating its observations,
        # including an empty observation collection. Ref(p) makes the dotted
        # constructor scalar; it never iterates the entries of p.
        # Retain the existing simplex-response metadata and predictive path.
        # Explicit Ref spells the same shared law on that path.
        if broadcast && length(args) == 1 && only(args) in simplex_parameters
            return Expr(:call, :Categorical, args...)
        end
        probabilities = Expr(:call, GlobalRef(@__MODULE__, :_ppl_categorical_probabilities), args...)
        return Expr(:call, law, GlobalRef(@__MODULE__, :_ppl_categorical_logdensity), probabilities)
    end
    if head === :Categorical
        # Materialize the constructor broadcast before broadcasting its laws
        # over observations. Scalar-valued arguments construct one checked law
        # even when the observations are empty; empty arrays construct none.
        probabilities = Expr(:call,
            GlobalRef(@__MODULE__, :_ppl_categorical_broadcast_probabilities), args...)
        return Expr(:., law, Expr(:tuple,
            GlobalRef(@__MODULE__, :_ppl_categorical_logdensity), probabilities))
    end
    density = head === :MvNormal ? :_ppl_mvnormal_logdensity :
        :_ppl_mvnormal_cholesky_logdensity
    f = GlobalRef(@__MODULE__, density)
    return dotted ? Expr(:., law, Expr(:tuple, f, args...)) :
        Expr(:call, law, f, args...)
end

# Observed Multinomial counts take RK's owned `multinomial` law, whose graph
# composes in the observation plate: rows of a count matrix
# (`eachrow(C) .~ Multinomial.(N, Ref(p))`), count columns, and a whole count
# vector (`c ~ Multinomial(N, p)`), with probabilities that are data, a
# definition, a sampled simplex or computed in the statement. The structural
# shared-simplex response keeps count columns over a declared Dirichlet
# simplex, `eachrow(hcat(c1, ...)) .~ Multinomial.(N, Ref(s))`, with its
# simplex metadata and prediction.
const _MULTINOMIAL_LOGDENSITY =
    GlobalRef(DistributionKernelSources, :multinomial_logdensity)

function _multinomial_observation_rhs(law, args; dotted::Bool, broadcast::Bool,
        simplex_parameters, count_columns::Bool)
    dotted && broadcast && count_columns && length(args) == 2 &&
        _is_ref_call(args[2]) && args[2].args[2] isa Symbol &&
        args[2].args[2] in simplex_parameters && return nothing
    length(args) == 2 && !any(a -> Meta.isexpr(a, (:parameters, :kw)), args) ||
        _sfail("`Multinomial` takes the trials and one probability vector: " *
            "observe count rows with `eachrow(C) .~ Multinomial.(N, Ref(p))`, " *
            "count columns with `eachrow(hcat(c1, c2, ...)) .~ " *
            "Multinomial.(N, Ref(p))` and one count vector with " *
            "`c ~ Multinomial(N, p)`; got $(length(args)) argument(s)")
    dotted && return Expr(:., law, Expr(:tuple, _MULTINOMIAL_LOGDENSITY, args...))
    # One law. Under `.~` every observed count vector shares it, as Julia
    # broadcasts a distribution as a scalar: its arguments are spelled
    # shared, `Ref(a)`, as an authored dotted call shares them.
    broadcast && return Expr(:., law, Expr(:tuple, _MULTINOMIAL_LOGDENSITY,
        (Expr(:call, :Ref, a) for a in args)...))
    return Expr(:call, law, _MULTINOMIAL_LOGDENSITY, args...)
end

_ppl_categorical_probabilities(n::Integer) =
    DistributionKernelSources._checked_categorical_probabilities(n)
_ppl_categorical_probabilities(p::Real) =
    DistributionKernelSources._checked_categorical_probabilities(p)
_ppl_categorical_probabilities(p::Real, ps::Real...) =
    DistributionKernelSources._checked_categorical_probabilities([p, ps...])

function _is_mv_ref_expr(x)
    Meta.isexpr(x, :call, 2) || return false
    h = x.args[1]
    h === :Ref && return true
    h isa GlobalRef && isdefined(h.mod, h.name) && isconst(h.mod, h.name) &&
        getglobal(h.mod, h.name) === Ref && return true
    return false
end

@inline _ppl_preconstructed_logdensity(value, law) = sampling_logdensity(law, value)
function _ppl_mvnormal_observation(mu::AbstractVector{<:Real}, S::AbstractMatrix{<:Real})
    prep = _prepare_mvnormal_factor(S, length(mu))
    return LogDensity(_ppl_mvnormal_cholesky_logdensity, mu, prep)
end
function _ppl_mvnormal_cholesky_observation(mu::AbstractVector{<:Real}, F::AbstractMatrix{<:Real})
    prep = _prepare_mvnormal_cholesky_factor(F, length(mu))
    return LogDensity(_ppl_mvnormal_cholesky_logdensity, mu, prep)
end
_ppl_mvnormal_observation(mu, S) = throw(ArgumentError(
    "MvNormal needs a numeric mean vector and covariance matrix"))
_ppl_mvnormal_cholesky_observation(mu, F) = throw(ArgumentError(
    "MvNormalCholesky needs a numeric mean vector and lower Cholesky factor"))

# Extract only broadcast axes and element vector width from a mean lane so
# active floating-point mean entries never flow into covariance preparation.
# Width codes: `>= 0` = element vector length, `-1` = non-vector element,
# `-2` = empty collection (no active element to inspect).
@inline _mv_active_width(x::Base.RowSlices, present) = size(parent(x), 2)
@inline _mv_active_width(x::Base.ColumnSlices, present) = size(parent(x), 1)
@inline _mv_active_width(x::AbstractArray{<:Number}, present) = -1
@inline _mv_active_width(x::Number, present) = -1
@inline _mv_active_width(x::Base.RefValue{<:AbstractVector}, present) = length(x[])
@inline _mv_active_width(x::Base.RefValue, present) = -1
function _mv_active_width(x::AbstractArray, present)
    isempty(x) && return -2
    if present !== nothing && axes(x) == axes(present)
        idx = findfirst(present)
        idx === nothing && return -2
        v = x[idx]
        return v isa AbstractVector ? length(v) : -1
    end
    v = first(x)
    return v isa AbstractVector ? length(v) : -1
end
_mv_active_width(x, present) = x isa AbstractVector ? length(x) : -1

@inline _ppl_broadcast_shape_and_width(mu) =
    (axes(Base.broadcastable(mu)), _mv_active_width(mu, nothing))
@inline _ppl_broadcast_shape_and_width(mu, present) =
    (axes(Base.broadcastable(mu)), _mv_active_width(mu, present))
@inline _ppl_shared_shape_and_width(mu) =
    ((), mu isa AbstractVector ? length(mu) : -1)
@inline _ppl_broadcast_present_info(present) =
    (axes(Base.broadcastable(present)), any(present))

@inline function _mv_has_active_cell(bshape::Tuple, pres_info)
    any(isempty, bshape) && return false
    pres_info === nothing && return true
    return pres_info[2]
end

@noinline _broadcast_mvnormal_shape_error(family, matrix) =
    throw(ArgumentError("$family observes one vector per cell from a mean " *
        "vector and a $matrix (bind the response as one vector per index)"))

# Validate and factor a shared covariance / Cholesky factor once outside an
# observation plate. Receives only pure-integer `(axes, width)` tuples from
# observations and means (and optional `(axes, has_any)` from presence masks)
# so no `RowSlices` or array pointers enter covariance preparation alongside
# active parameters. When the broadcast domain is empty (or every lane is
# absent), skip validation and return an empty concrete `_PreparedMvNormalFactor`,
# matching Julia's dotted constructor semantics (`MvNormal.(eachrow(M), Ref(S))`
# constructs zero laws on zero rows).
function _prepare_mvnormal_shared_impl(obs_sw::Tuple, mu_sw::Tuple, S::AbstractMatrix{<:Real},
        pres_info, ::Val{cholesky}) where {cholesky}
    obs_axes, obs_width = obs_sw
    mu_axes, mu_width = mu_sw
    bshape = pres_info === nothing ?
        Base.Broadcast.broadcast_shape(obs_axes, mu_axes) :
        Base.Broadcast.broadcast_shape(obs_axes, mu_axes, pres_info[1])
    if !_mv_has_active_cell(bshape, pres_info)
        return _empty_prepared_mvnormal_factor(eltype(S))
    end
    family = cholesky ? "MvNormalCholesky" : "MvNormal"
    matrix = cholesky ? "factor" : "covariance"
    (obs_width < 0 || mu_width < 0) &&
        _broadcast_mvnormal_shape_error(family,
            cholesky ? "lower Cholesky factor" : "covariance matrix")
    mu_width == obs_width || throw(DimensionMismatch("$family observes a vector of " *
        "length $obs_width, but its mean has length $mu_width"))
    size(S) == (obs_width, obs_width) || throw(DimensionMismatch("$family observes a vector of " *
        "length $obs_width, but its $matrix has size $(size(S))"))
    return cholesky ?
        _prepare_mvnormal_cholesky_factor(S, obs_width) :
        _prepare_mvnormal_factor(S, obs_width)
end

_ppl_prepare_mvnormal_shared(obs_sw::Tuple, mu_sw::Tuple, S::AbstractMatrix{<:Real},
        pres_info = nothing) =
    _prepare_mvnormal_shared_impl(obs_sw, mu_sw, S, pres_info, Val(false))
_ppl_prepare_mvnormal_shared(obs_sw::Tuple, mu_sw::Tuple, S, pres_info = nothing) = S

_ppl_prepare_mvnormal_cholesky_shared(obs_sw::Tuple, mu_sw::Tuple, F::AbstractMatrix{<:Real},
        pres_info = nothing) =
    _prepare_mvnormal_shared_impl(obs_sw, mu_sw, F, pres_info, Val(true))
_ppl_prepare_mvnormal_cholesky_shared(obs_sw::Tuple, mu_sw::Tuple, F, pres_info = nothing) = F

function _prepare_mvnormal_broadcast_cov_impl(obs_sw::Tuple, mu_sw::Tuple,
        cov::Base.RefValue{<:AbstractMatrix{<:Real}}, pres_info, ::Val{cholesky}) where {cholesky}
    return _prepare_mvnormal_shared_impl(obs_sw, mu_sw, cov[], pres_info, Val(cholesky))
end

function _prepare_mvnormal_broadcast_cov_impl(obs_sw::Tuple, mu_sw::Tuple,
        cov::AbstractArray{<:AbstractMatrix{<:Real}}, pres_info, ::Val{cholesky}) where {cholesky}
    obs_axes, obs_width = obs_sw
    mu_axes, mu_width = mu_sw
    cov_axes = axes(cov)
    bshape = pres_info === nothing ?
        Base.Broadcast.broadcast_shape(obs_axes, mu_axes, cov_axes) :
        Base.Broadcast.broadcast_shape(obs_axes, mu_axes, cov_axes, pres_info[1])
    E = eltype(eltype(cov))
    if !_mv_has_active_cell(bshape, pres_info) || length(cov) != 1
        return _empty_prepared_mvnormal_factor(E)
    end
    S = first(cov)
    family = cholesky ? "MvNormalCholesky" : "MvNormal"
    matrix = cholesky ? "factor" : "covariance"
    (obs_width < 0 || mu_width < 0) &&
        _broadcast_mvnormal_shape_error(family,
            cholesky ? "lower Cholesky factor" : "covariance matrix")
    mu_width == obs_width || throw(DimensionMismatch("$family observes a vector of " *
        "length $obs_width, but its mean has length $mu_width"))
    size(S) == (obs_width, obs_width) || throw(DimensionMismatch("$family observes a vector of " *
        "length $obs_width, but its $matrix has size $(size(S))"))
    return cholesky ?
        _prepare_mvnormal_cholesky_factor(S, obs_width) :
        _prepare_mvnormal_factor(S, obs_width)
end

_ppl_prepare_mvnormal_broadcast_cov(obs_sw::Tuple, mu_sw::Tuple,
        cov::Union{Base.RefValue{<:AbstractMatrix{<:Real}},
                   AbstractArray{<:AbstractMatrix{<:Real}}},
        pres_info = nothing) =
    _prepare_mvnormal_broadcast_cov_impl(obs_sw, mu_sw, cov, pres_info, Val(false))
_ppl_prepare_mvnormal_broadcast_cov(obs_sw::Tuple, mu_sw::Tuple, cov, pres_info = nothing) =
    _empty_prepared_mvnormal_factor(Float64)

_ppl_prepare_mvnormal_cholesky_broadcast_cov(obs_sw::Tuple, mu_sw::Tuple,
        cov::Union{Base.RefValue{<:AbstractMatrix{<:Real}},
                   AbstractArray{<:AbstractMatrix{<:Real}}},
        pres_info = nothing) =
    _prepare_mvnormal_broadcast_cov_impl(obs_sw, mu_sw, cov, pres_info, Val(true))
_ppl_prepare_mvnormal_cholesky_broadcast_cov(obs_sw::Tuple, mu_sw::Tuple, cov, pres_info = nothing) =
    _empty_prepared_mvnormal_factor(Float64)

# This is the constructor broadcast itself. A vector of numeric probabilities
# therefore calls Categorical on numbers; it cannot silently become one law.
function _ppl_categorical_broadcast_probabilities(args...)
    probabilities = _ppl_categorical_probabilities.(args...)
    # A broadcast over numbers constructs one law. Keep its probability
    # vector scalar to the subsequent broadcast over declared variates.
    return probabilities isa AbstractVector{<:Real} ? Ref(probabilities) : probabilities
end
_categorical_broadcast_argument(a) = Meta.isexpr(a, :call) && length(a.args) >= 2 &&
    a.args[1] === GlobalRef(@__MODULE__, :_ppl_categorical_broadcast_probabilities)
