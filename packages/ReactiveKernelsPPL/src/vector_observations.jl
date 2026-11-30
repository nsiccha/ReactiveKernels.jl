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
            inner.args[1] in heads && return inner
        return rhs
    end
    _is_dotted_call(rhs) && rhs.args[1] in heads || return rhs
    args = rhs.args[2].args
    all(a -> a isa Number || _is_ref_call(a), args) || return rhs
    return Expr(:call, rhs.args[1],
        (a isa Number ? a : a.args[2] for a in args)...)
end

function _vector_observation_rhs(rhs; broadcast::Bool, simplex_parameters=Set{Symbol}())
    if _is_ref_call(rhs)
        # Ref shares the resulting law, not each of its constructor inputs.
        # Only a plain constructor is necessarily one law here.
        (!broadcast || _is_dotted_call(rhs.args[2])) && return nothing
        return _vector_observation_rhs(rhs.args[2]; broadcast, simplex_parameters)
    end
    dotted = _is_dotted_call(rhs)
    (dotted || Meta.isexpr(rhs, :call)) && !isempty(rhs.args) || return nothing
    head = rhs.args[1]
    density = head === :Categorical ? :_ppl_checked_categorical_logdensity :
        head === :MvNormal ? :_ppl_mvnormal_logdensity :
        head === :MvNormalCholesky ? :_ppl_mvnormal_cholesky_logdensity : nothing
    density === nothing && return nothing
    args = dotted ? rhs.args[2].args : rhs.args[2:end]
    law = GlobalRef(@__MODULE__, :LogDensity)
    if head in (:MvNormal, :MvNormalCholesky) && !dotted
        constructor = head === :MvNormal ? :_ppl_mvnormal_observation :
            :_ppl_mvnormal_cholesky_observation
        # This constructor is a shared argument to the outer density, so it
        # runs before the observation plate, including an empty plate.
        constructed = Expr(:call, GlobalRef(@__MODULE__, constructor), args...)
        return Expr(:call, law, GlobalRef(@__MODULE__, :_ppl_preconstructed_logdensity), constructed)
    end
    if head === :Categorical && (!dotted || length(args) == 1 && _is_ref_call(only(args)))
        # Construct and check a shared law before iterating its observations,
        # including an empty observation collection. Ref(p) makes the dotted
        # constructor scalar; it never iterates the entries of p.
        values = dotted ? Any[only(args).args[2]] : args
        # Retain the existing simplex-response metadata and predictive path.
        # Explicit Ref spells the same shared law on that path.
        if broadcast && length(values) == 1 && only(values) in simplex_parameters
            return Expr(:call, :Categorical, values...)
        end
        probabilities = Expr(:call, GlobalRef(@__MODULE__, :_ppl_categorical_probabilities), values...)
        return Expr(:call, law, GlobalRef(@__MODULE__, :_ppl_categorical_logdensity), probabilities)
    end
    f = GlobalRef(@__MODULE__, density)
    return dotted ? Expr(:., law, Expr(:tuple, f, args...)) :
        Expr(:call, law, f, args...)
end

function _ppl_checked_categorical_logdensity(value::Integer, probabilities::AbstractVector)
    return _ppl_categorical_logdensity(value,
        _ppl_categorical_probabilities(probabilities))
end

_ppl_categorical_probabilities(n::Integer) =
    DistributionKernelSources._checked_categorical_probabilities(n)
_ppl_categorical_probabilities(p::Real) =
    DistributionKernelSources._checked_categorical_probabilities(p)
_ppl_categorical_probabilities(p::Real, ps::Real...) =
    DistributionKernelSources._checked_categorical_probabilities([p, ps...])
_ppl_checked_categorical_logdensity(value::Integer, n::Integer) =
    _ppl_checked_categorical_logdensity(value, _ppl_categorical_probabilities(n))
_ppl_checked_categorical_logdensity(value::Integer, p::Real) =
    _ppl_checked_categorical_logdensity(value, _ppl_categorical_probabilities(p))
_ppl_checked_categorical_logdensity(value::Integer, p::Real, q::Real, ps::Real...) =
    _ppl_categorical_logdensity(value, _ppl_categorical_probabilities(p, q, ps...))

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
