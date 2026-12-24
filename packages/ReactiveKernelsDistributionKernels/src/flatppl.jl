"""
    ReactiveKernelsDistributionKernels.flatppl_law(kernel, args::Tuple; broadcast=false, ports=nothing)

Format a law for a core FlatPPL draw or `logdensityof`. Pass the actual
`DistributionKernelSources` constructor and trusted FlatPPL expressions in
its positional order. For example, `gamma` takes shape and rate, whereas
`exponential` takes scale. Use `broadcast=true` when at least one argument
is a vector and each other argument is a scalar or a matching vector.
For positive and unit-interval laws this emits an explicit lambda so
FlatPPL infers the support when constructing a posterior's coordinates.

For Poisson, Bernoulli and Binomial, `ports` can select an alternative
input coordinate. Pass `(:log_rate,)`, `(:logit,)` or `(:n, :logit)`
respectively. Keep the predictor in that coordinate. The constructor
applies `exp` or `invlogit` once. The natural tuples `(:rate,)`,
`(:p,)` and `(:n, :p)` give the ordinary positional forms.

Pass the predictor first when selecting one of these port pairs.

- `negative_binomial2`: `(:mu, :phi)` or `(:log_mu, :phi)`.
- `gamma`: `(:mu, :shape)`, `(:log_mu, :shape)`, `(:scale, :shape)` or
  `(:log_scale, :shape)`. A log scale `u` gives the rate `exp(-u)`.
- `beta`: `(:mu, :precision)` or `(:logit_mu, :precision)`.
- `weibull`: `(:theta, :k)` or `(:log_theta, :k)`.

Keep the second argument on its natural scale. For a Beta logit, the
two shapes use opposite logits so the smaller shape survives rounding.
Omit `ports` for the kernel's positional arguments.

The caller supplies the constructor's valid parameter domain, including
finite positive rates after conversion. For `negative_binomial` the
probability must be strictly between zero and one. Keep any necessary
support checks, truncation or normalization around the call. A scalar
law shared by several independent draws needs `iid` at the call site.
"""
function flatppl_law(kernel, args::Tuple; broadcast::Bool=false, ports=nothing)
    all(x -> x isa AbstractString, args) ||
        throw(ArgumentError("FlatPPL law arguments must be source expressions"))
    D = DistributionKernelSources
    dot = broadcast ? "." : ""
    function count_args(n)
        length(args) == n || throw(ArgumentError("expected $n FlatPPL law arguments"))
    end
    function broadcast_law(unary)
        params = unary ? "x" : "(x, y)"
        law = flatppl_law(kernel, unary ? ("x",) : ("x", "y"); ports)
        "broadcast($params -> $law, $(join(args, ", ")))"
    end
    if ports !== nothing
        if kernel === D.negative_binomial2 || kernel === D.gamma ||
           kernel === D.beta || kernel === D.weibull
            count_args(2)
            broadcast && return broadcast_law(false)
            return flatppl_law(kernel, _flatppl_response_args(kernel, ports, args...))
        end
        natural, linked, transform = if kernel === D.poisson
            ((:rate,), (:log_rate,), "exp")
        elseif kernel === D.bernoulli
            ((:p,), (:logit,), "invlogit")
        elseif kernel === D.binomial
            ((:n, :p), (:n, :logit), "invlogit")
        else
            throw(ArgumentError("no FlatPPL port selection for this distribution kernel"))
        end
        count_args(length(natural))
        if ports === linked
            broadcast && return broadcast_law(length(args) == 1)
            return flatppl_law(kernel, (Base.front(args)..., "$transform($(last(args)))"))
        end
        ports === natural || throw(ArgumentError("expected ports $natural or $linked"))
    end
    # A dotted constructor can infer a real vector even when each draw
    # has bounded support. Keep the scalar constructor visible to inference,
    # including the conversion from exponential scale to rate.
    if broadcast && any(k -> kernel === k, (D.exponential, D.chi_squared, D.lognormal,
                                              D.beta, D.gamma, D.inverse_gamma, D.weibull))
        unary = kernel === D.exponential || kernel === D.chi_squared
        count_args(unary ? 1 : 2)
        return broadcast_law(unary)
    end
    for (object, name, n) in ((D.normal, "Normal", 2),
                              (D.cauchy, "Cauchy", 2),
                              (D.laplace, "Laplace", 2),
                              (D.logistic, "Logistic", 2),
                              (D.chi_squared, "ChiSquared", 1),
                              (D.lognormal, "LogNormal", 2),
                              (D.binomial, "Binomial", 2),
                              (D.bernoulli, "Bernoulli", 1),
                              (D.poisson, "Poisson", 1),
                              (D.beta, "Beta", 2),
                              (D.gamma, "Gamma", 2),
                              (D.inverse_gamma, "InverseGamma", 2),
                              (D.weibull, "Weibull", 2))
        kernel === object || continue
        count_args(n)
        return "$name$dot($(join(args, ", ")))"
    end
    if kernel === D.uniform
        count_args(2)
        lo, hi = args
        broadcast && return "broadcast((a, b) -> Uniform(interval(a, b)), $lo, $hi)"
        return "Uniform(interval($lo, $hi))"
    elseif kernel === D._categorical_distribution || kernel === D.dirichlet
        count_args(1)
        broadcast && throw(ArgumentError("expected one vector parameter"))
        name = kernel === D.dirichlet ? "Dirichlet" : "Categorical"
        return "$name($(only(args)))"
    elseif kernel === D.exponential
        count_args(1)
        return "Exponential$dot(1.0 $dot/ ($(only(args))))"
    elseif kernel === D.negative_binomial2
        count_args(2)
        mu, phi = args
        return "NegativeBinomial$dot($phi, (($phi) $dot/ ($mu)))"
    elseif kernel === D.negative_binomial
        count_args(2)
        r, p = args
        # The target uses the shape and rate of a Poisson mixing law.
        return "NegativeBinomial$dot($r, (($p) $dot/ (1.0 $dot- ($p))))"
    elseif kernel === D.student_t
        count_args(3)
        nu, loc, scale = args
        broadcast && return "broadcast((d, m, s) -> locscale(StudentT(d), m, s), $nu, $loc, $scale)"
        return "locscale(StudentT($nu), $loc, $scale)"
    end
    throw(ArgumentError("no FlatPPL law for this distribution kernel"))
end

# Convert a selected pair to the kernel's positional arguments. Doing
# this inside the scalar law also handles a shared predictor or shape.
function _flatppl_response_args(kernel, ports, x, y)
    D = DistributionKernelSources
    if kernel === D.negative_binomial2
        ports === (:mu, :phi) && return (x, y)
        ports === (:log_mu, :phi) && return ("exp($x)", y)
    elseif kernel === D.gamma
        ports === (:shape, :rate) && return (x, y)
        ports === (:mu, :shape) && return (y, "(($y) / ($x))")
        ports === (:log_mu, :shape) && return (y, "exp(log($y) - ($x))")
        ports === (:scale, :shape) && return (y, "(1.0 / ($x))")
        ports === (:log_scale, :shape) && return (y, "exp(-($x))")
    elseif kernel === D.beta
        ports === (:a, :b) && return (x, y)
        ports === (:mu, :precision) &&
            return ("(($y) * ($x))", "(($y) * (1.0 - ($x)))")
        ports === (:logit_mu, :precision) &&
            return ("(($y) * invlogit($x))", "(($y) * invlogit(-($x)))")
    elseif kernel === D.weibull
        ports === (:k, :theta) && return (x, y)
        ports === (:theta, :k) && return (y, x)
        ports === (:log_theta, :k) && return (y, "exp($x)")
    end
    throw(ArgumentError("unsupported FlatPPL response ports $ports for this distribution kernel"))
end

# Where Julia throws a `DistributionParameterFailure`, the sampler rejects the
# trial point and goes on. The target has no exceptions and answers NaN there.
# A finite negative value stops Julia with a `DomainError`, so the source must
# rule it out. The ordinary check stops Julia for every failure, and RK keeps
# refusing it.
function ReactiveKernels._flatppl_function_call(ctx,
        ::typeof(DistributionKernelSources._checked_trial_distribution_parameter), args)
    F = ReactiveKernels._FlatPPL
    x, nonnegative = args
    F.never_negative(ctx, x) || F.unsupported("a distribution parameter could be negative, " *
        "where Julia stops with an error. Compute it from values that cannot be, such as exp(x)")
    zero_allowed = F.literal_value(ctx, nonnegative)
    zero_allowed isa Bool || F.unsupported("a parameter check whose rule the source does not fix")
    # Both arms run, so the quotient reads 1 / 1 at a valid value.
    name = F.once!(ctx, zero_allowed ? :nonnegative : :positive) do id
        valid = zero_allowed ? "(0.0 <= x)" : "((0.0 <= x) && !(x <= 0.0))"
        "$id(x) = ifelse($valid, x, ifelse($valid, 1.0, x) / ifelse($valid, 1.0, x))"
    end
    x = F.to_real(x)
    F.nonnegative!(ctx, F.Term("$name$(x.n === nothing ? "" : ".")($x)", Float64, x.n, nothing, x.mapped))
end
# 1 is a valid parameter, so the check returns it with derivative one.
ReactiveKernels._flatppl_valid_in_arm(ctx,
    ::typeof(DistributionKernelSources._checked_trial_distribution_parameter)) = true
