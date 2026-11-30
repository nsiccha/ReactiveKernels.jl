# Public-API diagnostic for constructor validation costs. Invalid probability
# vectors are controls, not supported models or an invitation to skip checks.
module WrenCategoricalDomainProbe
using Distributions
using WrenCore: WrenCore, @wren
using WrenDists: WrenDists

@wren function observed_probability(p, y)
    @observe y ~ WrenDists.Categorical(p)
end

function result(f)
    try
        return repr(f())
    catch error
        return string(typeof(error), ": ", sprint(showerror, error))
    end
end

for p in ([0.2, 0.3, 0.5], [0.2, 0.3, 0.4], [-0.2, 0.3, 0.9])
    native = result(() -> logpdf(Categorical(p), 2))
    wren = result(() -> WrenCore.logjoint(observed_probability(p, 2),
        WrenCore.VarNamedTuple()))
    println("CATEGORICAL_DOMAIN p=", repr(p), " native=", native, " wren=", wren)
end
end
