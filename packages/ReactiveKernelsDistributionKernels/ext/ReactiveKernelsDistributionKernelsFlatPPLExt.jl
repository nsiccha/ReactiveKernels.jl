# The checked distribution parameter in FlatPPL.
module ReactiveKernelsDistributionKernelsFlatPPLExt

import ReactiveKernelsFlatPPL as F
using ReactiveKernelsDistributionKernels: DistributionKernelSources

# Where Julia throws a `DistributionParameterFailure`, the sampler rejects the
# trial point and goes on. The target has no exceptions and answers NaN there.
# A finite negative value stops Julia with a `DomainError`, so the source must
# rule it out. The ordinary check stops Julia for every failure, and RK keeps
# refusing it.
function F.translate_call(ctx,
        ::typeof(DistributionKernelSources._checked_trial_distribution_parameter), args)
    x, nonnegative = args
    F.never_negative(ctx, x) || F.refuse("a distribution parameter could be negative, " *
        "where Julia stops with an error. Compute it from values that cannot be, such as exp(x)")
    zero_allowed = F.literal(ctx, nonnegative)
    zero_allowed isa Bool || F.refuse("a parameter check whose rule the source does not fix")
    # Both arms run, so the quotient reads 1 / 1 at a valid value.
    name = F.helper!(ctx, zero_allowed ? :nonnegative : :positive) do id
        valid = zero_allowed ? "(0.0 <= x)" : "((0.0 <= x) && !(x <= 0.0))"
        "$id(x) = ifelse($valid, x, ifelse($valid, 1.0, x) / ifelse($valid, 1.0, x))"
    end
    x = F.to_real(x)
    F.nonnegative!(ctx, F.Operand("$name$(x.n === nothing ? "" : ".")($x)", Float64, x.n, nothing, x.mapped))
end
# 1 is a valid parameter, so the check returns it with derivative one.
F.valid_in_arm(ctx,
    ::typeof(DistributionKernelSources._checked_trial_distribution_parameter)) = true

end
