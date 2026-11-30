# Ordinary-Reverse reproducer for the scalar response-family acceptance case.
# Run in the matched RKPPL/Enzyme environment under a bounded compute token.
using ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
import Distributions as D
case = get(ENV, "SCALAR_AD_CASE", "poisson")
case in ("poisson", "censored") || error("unknown SCALAR_AD_CASE")
ast = case == "poisson" ? quote
    t ~ Normal(0, 1)
    y .~ Poisson.(exp(t))
end : quote
    t ~ Normal(0, 1)
    y .~ censored.(Normal.(t, s), lo, hi)
end
inputs = case == "poisson" ? (;) : (; s=1.3, lo=0.0, hi=2.0)
observations = case == "poisson" ? (; y=2) : (; y=0.0)
println("SCALAR_AD_BEGIN case=", case, " julia=", VERSION,
    " enzyme=", pathof(Enzyme), " core=", pathof(Enzyme.EnzymeCore))
flush(stdout)
bound = RKPPLModel(ast, @__MODULE__)(; inputs...) | observations
built = build_kernel(bound)
u = unconstrain(built.layout, (; t=0.2))
expected(v) = D.logpdf(D.Normal(), only(v)) + (case == "poisson" ?
    D.logpdf(D.Poisson(exp(only(v))), observations.y) :
    D.logpdf(D.censored(D.Normal(only(v), inputs.s), inputs.lo, inputs.hi), observations.y))
primal = Base.invokelatest(prepare_query(built, bound, :sampler), u)
@assert isapprox(primal, expected(u); rtol=1e-11, atol=1e-11)
println("SCALAR_AD_PRIMAL_PASS case=", case, " value=", primal)
flush(stdout)
get(ENV, "SCALAR_AD_PREPARE", "1") == "0" && exit()
sampler = prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
println("SCALAR_AD_PREPARED case=", case)
flush(stdout)
value, grad = Base.invokelatest(sampler_value_and_gradient!, sampler, similar(u), u)
h = cbrt(eps(Float64))
@assert isapprox(value, expected(u); rtol=1e-11, atol=1e-11)
@assert isapprox(only(grad), (expected(u .+ h)-expected(u .- h))/(2h); rtol=2e-5, atol=2e-7)
println("SCALAR_AD_PASS case=", case, " gradient=", grad)
