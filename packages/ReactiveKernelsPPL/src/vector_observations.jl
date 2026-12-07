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

_ppl_preconstructed_logdensity(value, law) = sampling_logdensity(law, value)
function _ppl_mvnormal_observation(mu::AbstractVector{<:Real}, S::AbstractMatrix{<:Real})
    F = _covariance_cholesky(S, length(mu))
    return LogDensity(_ppl_mvnormal_cholesky_logdensity, mu, F)
end
function _ppl_mvnormal_cholesky_observation(mu::AbstractVector{<:Real}, F::AbstractMatrix{<:Real})
    _cholesky_factor_logdet(F, length(mu))
    return LogDensity(_ppl_mvnormal_cholesky_logdensity, mu, F)
end
_ppl_mvnormal_observation(mu, S) = throw(ArgumentError(
    "MvNormal needs a numeric mean vector and covariance matrix"))
_ppl_mvnormal_cholesky_observation(mu, F) = throw(ArgumentError(
    "MvNormalCholesky needs a numeric mean vector and lower Cholesky factor"))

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
