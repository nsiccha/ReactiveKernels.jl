# Distribution vocabulary. A `Law` is one distribution constructor call as an
# `@rkppl` program spells it, optionally inside `truncated` (renormalized) or
# `restricted` (support only). Dotting applies to the constructor calls, never
# to their arguments, so one `Law` renders a scalar and an elementwise statement.

struct Law
    head::Symbol
    args::Vector{Any}
    wrapper::Union{Nothing,Symbol}
    bounds::Tuple{Any,Any}
end
Law(head::Symbol, args::Vector{Any}) = Law(head, args, nothing, (nothing, nothing))
_bounded(law::Law, wrapper::Symbol, lower, upper) =
    Law(law.head, law.args, wrapper, (lower, upper))

_is_dotted_call(ex) = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)

_call(dotted::Bool, f, args) =
    dotted ? Expr(:., f, Expr(:tuple, args...)) : Expr(:call, f, args...)

function _law_expr(law::Law; dotted::Bool = false)
    inner = _call(dotted, law.head, law.args)
    law.wrapper === nothing && return inner
    return _call(dotted, law.wrapper, Any[inner, law.bounds...])
end

_is_flat(law::Law) = law.head === :Flat

# WrenDists constructors that an `@rkppl` program spells with the same
# arguments in the same order, once Wren's default arguments are written out.
# `nothing` marks an argument without a default.
const _SHARED_LAWS = Tuple{Any,Symbol,Tuple}[
    (WrenDists.Normal, :Normal, (0.0, 1.0)),
    (WrenDists.LogNormal, :LogNormal, (0.0, 1.0)),
    (WrenDists.Cauchy, :Cauchy, (0.0, 1.0)),
    (WrenDists.Laplace, :Laplace, (0.0, 1.0)),
    (WrenDists.Logistic, :Logistic, (0.0, 1.0)),
    (WrenDists.Exponential, :Exponential, (1.0,)),
    (WrenDists.Gamma, :Gamma, (1.0, 1.0)),
    (WrenDists.InverseGamma, :InverseGamma, (1.0, 1.0)),
    (WrenDists.Weibull, :Weibull, (1.0, 1.0)),
    (WrenDists.Beta, :Beta, (1.0, 1.0)),
    (WrenDists.Uniform, :Uniform, (0.0, 1.0)),
    (WrenDists.TDist, :StudentT, (nothing, 0.0, 1.0)),
    (WrenDists.Flat, :Flat, ()),
    (WrenDists.Bernoulli, :Bernoulli, (0.5,)),
    (WrenDists.BernoulliLogit, :BernoulliLogit, (0.0,)),
    (WrenDists.Binomial, :Binomial, (1, 0.5)),
    (WrenDists.BinomialLogit, :BinomialLogit, (1, 0.0)),
    (WrenDists.NegativeBinomial, :NegativeBinomial, (1.0, 0.5)),
    (WrenDists.Poisson, :Poisson, (1.0,)),
    (WrenDists.PoissonLog, :PoissonLog, (0.0,)),
    (WrenDists.Categorical, :Categorical, (nothing,)),
]

# Laws whose argument is a whole vector (class probabilities), not a number.
# Every element of an array statement shares that vector, so the constructor
# is never dotted over it.
const _VECTOR_ARGUMENT_LAWS = Set{Symbol}((:Categorical,))
_takes_vectors(law::Law) = law.head in _VECTOR_ARGUMENT_LAWS

# The `@rkppl` names of distributions of integers.
const _INTEGER_LAWS = union(
    Set{Symbol}(name for (wren, name, _) in _SHARED_LAWS if wren <: WrenDists.DiscreteUnivariateDist),
    Set{Symbol}((:Categorical, :DiscreteUniform, :Multinomial)))

# Those an `@rkppl` program holds as latent integer state: the values travel
# beside the real vector and every prepared query takes them (guide "Finite
# integer parameters"). The others have unbounded support, for which RKPPL
# has no latent state.
const _LATENT_INTEGER_LAWS = Set{Symbol}((:Bernoulli, :Binomial, :Categorical, :DiscreteUniform))

"""
The law of an unobserved variable as an `@rkppl` program declares it. A latent
integer on the logit scale is declared on the probability scale, the same law;
a latent integer of unbounded support is refused.
"""
function _latent_law(law::Law, name, statement)
    law.head in _INTEGER_LAWS || return law
    law.head === :BernoulliLogit &&
        return Law(:Bernoulli, Any[Expr(:call, :logistic, law.args[1])])
    law.head === :BinomialLogit &&
        return Law(:Binomial, Any[law.args[1], Expr(:call, :logistic, law.args[2])])
    law.head in _LATENT_INTEGER_LAWS && return law
    _refuse_unbounded_integer(law, name, statement)
end

# The finite integer declarations of RKPPL's guide "Finite integer parameters".
_refuse_unbounded_integer(law::Law, name, statement) = _refuse("`$(_shown(statement))`: " *
    "`$name` is an unobserved integer under `$(law.head)`. An `@rkppl` program holds an " *
    "unobserved integer under `Bernoulli`, `Binomial`, `Categorical` or `DiscreteUniform`; " *
    "observe `$name`")

# An `@rkppl` declaration of a parameter that the program can hold.
_check_latent(law::Law, name, statement) =
    law.head in _INTEGER_LAWS && !(law.head in _LATENT_INTEGER_LAWS) ?
        _refuse_unbounded_integer(law, name, statement) : law

# WrenDists' half distributions truncate a location-scale distribution at
# zero: constructor => the `@rkppl` name of that distribution and the default
# arguments. A zero location has its own `@rkppl` name where one exists.
const _HALF_LAWS = Tuple{Any,Symbol,Tuple,Union{Nothing,Symbol}}[
    (WrenDists.HalfNormal, :Normal, (0.0, 1.0), :HalfNormal),
    (WrenDists.HalfCauchy, :Cauchy, (0.0, 1.0), :HalfCauchy),
    (WrenDists.HalfTDist, :StudentT, (nothing, 0.0, 1.0), nothing),
]

_is_zero(x) = x isa Number && iszero(x)
_is_infinity(x) = x === :Inf || (x isa Number && x == Inf)

function _with_defaults(args, defaults::Tuple, constructor, statement)
    length(args) <= length(defaults) || _refuse(
        "`$(_shown(statement))`: `$constructor` takes at most $(length(defaults)) arguments")
    full = Any[args...]
    for i in (length(args) + 1):length(defaults)
        defaults[i] === nothing && _refuse(
            "`$(_shown(statement))`: `$constructor` needs argument $i")
        push!(full, defaults[i])
    end
    return full
end

# The object a call head names in `mod`, or `nothing`.
function _resolve(mod::Module, f)
    f isa Symbol && return isdefined(mod, f) ? getglobal(mod, f) : nothing
    f isa GlobalRef && return _resolve(f.mod, f.name)
    if Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode
        parent = _resolve(mod, f.args[1])
        return parent isa Module ? _resolve(parent, f.args[2].value) : nothing
    end
    return f isa Union{Type,Function} ? f : nothing
end

_from_distributions(T) =
    T isa Type && nameof(Base.moduleroot(parentmodule(T))) === :Distributions

"""
The `@rkppl` law of the distribution constructor call `rhs` of a Wren model
defined in `mod`. `statement` is the whole statement, for error messages.
"""
function _rkppl_law(rhs, mod::Module, statement)
    Meta.isexpr(rhs, :call) || _refuse("`$(_shown(statement))`: the right-hand side " *
        "must be a distribution constructor call")
    any(a -> Meta.isexpr(a, (:kw, :parameters)), rhs.args) && _refuse(
        "`$(_shown(statement))`: keyword arguments of a distribution are not translated")
    constructor, args = rhs.args[1], rhs.args[2:end]
    T = _resolve(mod, constructor)
    T === nothing && _refuse("`$(_shown(statement))`: `$(_shown(constructor))` is not " *
        "defined in $mod")
    for (wren, name, defaults) in _SHARED_LAWS
        T === wren && return Law(name, _with_defaults(args, defaults, constructor, statement))
    end
    for (wren, name, defaults, half) in _HALF_LAWS
        T === wren || continue
        full = _with_defaults(args, defaults, constructor, statement)
        location = full[end - 1]
        half !== nothing && _is_zero(location) && return Law(half, Any[full[end]])
        return _bounded(Law(name, full), :truncated, 0, :Inf)
    end
    T === WrenDists.PositiveFlat && isempty(args) &&
        return _bounded(Law(:Flat, Any[]), :restricted, 0, :Inf)
    T === WrenDists.TruncatedFlat && length(args) == 2 &&
        return _bounded(Law(:Flat, Any[]), :restricted, args[1], args[2])
    # A Distributions.jl constructor keeps its name where an `@rkppl` program
    # spells its own distribution by it. Any other name would run the
    # Distributions.jl object inside the program.
    _from_distributions(T) && ReactiveKernelsPPL._builtin_rhs_head(nameof(T)) &&
        return Law(nameof(T), Any[args...])
    T isa Function && _refuse("`$(_shown(statement))`: `$(_shown(constructor))` is a " *
        "function; submodels and distribution-valued functions are not translated")
    _refuse("`$(_shown(statement))`: `$(_shown(constructor))` has no `@rkppl` distribution")
end

# Whether the constructor call `rhs` makes a distribution of numbers. A
# parameter drawn from one is a scalar, and its arguments are numbers.
function _is_univariate(rhs, mod::Module)
    Meta.isexpr(rhs, :call) || return false
    T = _resolve(mod, rhs.args[1])
    T isa Type || return false
    T <: WrenDists.UnivariateDist && return true
    _from_distributions(T) || return false
    S = Base.unwrap_unionall(T)
    while S !== Any
        nameof(S) === :Distribution &&
            return nameof(Base.unwrap_unionall(S.parameters[1])) === :Univariate
        S = Base.unwrap_unionall(supertype(S))
    end
    return false
end
