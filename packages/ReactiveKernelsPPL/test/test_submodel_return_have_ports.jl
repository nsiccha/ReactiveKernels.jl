using Distributions, ReactiveKernels, ReactiveKernelsPPL, Test

# A submodel call's bare name is its return (rkppl-use §12). When the body
# returns a local, the call's name and the local's qualified name are one
# value, and the planned HAVE boundary reports the local's name (`g.b`). The
# name `prepare` accepted as a HAVE must also select the batched port
# (snag `vectorize-refuse-48a679df`).
@rkppl _srh_expression(n) = begin
    tau ~ LogNormal(0, 1)
    z[1:n] .~ Normal.(0, 1)
    return z .* tau
end
@rkppl _srh_local(n) = begin
    tau ~ LogNormal(0, 1)
    z[1:n] .~ Normal.(0, 1)
    b = z .* tau
    return b
end
@rkppl _srh_law(n) = begin
    tau ~ LogNormal(0, 1)
    b[1:n] .~ Normal.(0, tau)
    return b
end

const _SRH_LAW = @rkppl begin
    g ~ _srh_law(3)
    mu = g[gi]
    y .~ Normal.(mu, 1.0)
end
const _SRH_MODELS = (
    expression = @rkppl(begin
        g ~ _srh_expression(3)
        mu = g[gi]
        y .~ Normal.(mu, 1.0)
    end),
    local_value = @rkppl(begin
        g ~ _srh_local(3)
        mu = g[gi]
        y .~ Normal.(mu, 1.0)
    end),
    law = _SRH_LAW,
    law_merged = merge(_SRH_LAW, quote
        g.z[1:3] .~ Normal.(0, 1)
        g.b = g.z .* g.tau
    end),
)

@testset "a submodel's returned local as a batched HAVE ($label)" for (label, model) in
        pairs(_SRH_MODELS)
    data = (; gi = [1, 2, 3, 1], y = [0.1, 0.2, -0.3, 0.4])
    built = build_kernel(bind_data(lower_rkppl(model, data; conditioned = (:y,)), data))
    draws = randn(built.layout.total, 2)
    effects = [10.0 40.0; 20.0 50.0; 30.0 60.0]
    names = label === :expression ? (:g,) : (:g, Symbol("g.b"))
    for name in names
        scalar = ReactiveKernels.prepare(built.spec; have = (:unconstrained, name, :gi),
                                         want = :mu, bound = (; gi = data.gi))
        @test Base.invokelatest(scalar, draws[:, 1], effects[:, 1]) == effects[data.gi, 1]
        batch = ReactiveKernels.vectorize(scalar; batched = (:unconstrained, name))
        @test Base.invokelatest(batch, draws, effects) == effects[data.gi, :]
    end
end
